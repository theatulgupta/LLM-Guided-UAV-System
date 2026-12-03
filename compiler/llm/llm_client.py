"""OOP Advisor abstraction, deterministic/LLM clients, and extensible AdvisorRegistry."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Protocol, runtime_checkable

from compiler.config import get_settings
from compiler.graph.graph_summary import GraphSummary
from compiler.llm.prompts import (
    DEFAULT_PROMPT_MAX_CHARS,
    SYSTEM_PROMPT,
    build_prompt_report,
    build_system_prompt,
)
from compiler.llm.transport import (
    DEFAULT_PROVIDER_REGISTRY,
    PROVIDER_PRESETS,
    OpenAICompatibleTransport,
    ProviderRegistry,
    _extract_json_object,
    _openai_compatible_chat,
    _read_dotenv_var,
    _resolve_default_api_key,
    resolve_provider_config,
)
from compiler.schema_validate import SchemaError, validate_llm_proposal
from compiler.strategies import (
    ALLOWED_PASS_NAMES,
    ALLOWED_STRATEGY_NAMES,
    canonicalize_config,
    search_space,
)


@runtime_checkable
class Advisor(Protocol):
    """Contract for any strategy advisor consumed by the recommendation engine (DIP)."""

    name: str

    def propose(
        self,
        summary: GraphSummary,
        *,
        history_feedback: list[dict[str, Any]] | None = None,
    ) -> LlmProposal:
        """Propose an allowlisted configuration JSON payload."""


def _default_config(
    graph_optimization_level: str,
    *,
    execution_provider: str | None = None,
    intra_op_num_threads: int = 2,
) -> dict[str, Any]:
    ep = execution_provider or get_settings().preferred_execution_provider
    return {
        "execution_provider": ep,
        "graph_optimization_level": graph_optimization_level,
        "precision": "fp32",
        "execution_mode": "sequential",
        "intra_op_num_threads": intra_op_num_threads,
        "inter_op_num_threads": 1,
        "enable_mem_pattern": True,
    }


@dataclass(frozen=True, slots=True)
class LlmProposal:
    """Validated strategy proposal and attached LLM/prompt telemetry."""

    strategy: str
    rationale: str
    source: str
    config: dict[str, Any] | None = None
    passes: tuple[str, ...] | None = None
    raw_reply: str | None = None
    decision_ms: float | None = None
    attempts: int = 1
    first_try_valid: bool = True
    response_model: str | None = None
    prompt_text: str | None = None
    prompt_chars: int | None = None
    prompt_budget_satisfied: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize only the schema-governed fields of this proposal."""
        out: dict[str, Any] = {
            "strategy": self.strategy,
            "rationale": self.rationale,
            "source": self.source,
        }
        if self.config is not None:
            out["config"] = self.config
        if self.passes is not None:
            out["passes"] = list(self.passes)
        return out

    def telemetry_dict(self) -> dict[str, Any]:
        """Serialize full proposal including latency, retries, and prompt telemetry."""
        return asdict(self)


def proposal_from_dict(
    payload: dict[str, Any],
    *,
    raw_reply: str | None = None,
    decision_ms: float | None = None,
    attempts: int = 1,
    first_try_valid: bool = True,
    require_config: bool = True,
    allow_default_threads: bool = False,
    response_model: str | None = None,
    prompt_text: str | None = None,
    prompt_chars: int | None = None,
    prompt_budget_satisfied: bool | None = None,
) -> LlmProposal:
    """Validate raw JSON payload against llm-proposal schema and construct LlmProposal."""
    checked = validate_llm_proposal(
        {str(k): v for k, v in payload.items()},
        require_config=require_config,
        allow_default_threads=allow_default_threads,
    )
    cfg = checked.get("config")
    raw_passes = checked.get("passes")
    return LlmProposal(
        strategy=str(checked["strategy"]),
        rationale=str(checked["rationale"]),
        source=str(checked["source"]),
        config=dict(cfg) if isinstance(cfg, dict) else None,
        passes=tuple(str(p) for p in raw_passes) if isinstance(raw_passes, (list, tuple)) else None,
        raw_reply=raw_reply,
        decision_ms=decision_ms,
        attempts=attempts,
        first_try_valid=first_try_valid,
        response_model=response_model,
        prompt_text=prompt_text,
        prompt_chars=prompt_chars,
        prompt_budget_satisfied=prompt_budget_satisfied,
    )


def canonical_config_key(cfg: dict[str, Any], *, strategy_name: str = "baseline") -> str:
    """Return a deterministic JSON key for a canonicalized strategy configuration."""
    canon, _, _ = canonicalize_config(cfg, strategy_name=strategy_name)
    return json.dumps(canon, sort_keys=True, separators=(",", ":"))


def history_canonical_keys(
    history_feedback: list[dict[str, Any]] | None,
    *,
    model_sha256: str | None = None,
) -> set[str]:
    """Collect canonicalized config keys from history records for duplicate rejection."""
    seen: set[str] = set()
    if not history_feedback:
        return seen
    for rec in history_feedback:
        if not isinstance(rec, dict):
            continue
        rec_sha = (rec.get("model") or {}).get("sha256") if isinstance(rec.get("model"), dict) else None
        if model_sha256 and rec_sha and rec_sha != model_sha256:
            continue
        strat = rec.get("strategy")
        if not isinstance(strat, dict):
            continue
        cfg = strat.get("config")
        if isinstance(cfg, dict):
            sname = str(strat.get("strategy") or "baseline")
            seen.add(canonical_config_key(cfg, strategy_name=sname))
    return seen


class HeuristicLlmClient:
    """Deterministic coarse graph-feature advisor backed by config thresholds."""

    name = "heuristic"

    def propose(
        self,
        summary: GraphSummary,
        *,
        history_feedback: list[dict[str, Any]] | None = None,
    ) -> LlmProposal:
        """Select a conservative baseline configuration from node count and Conv count."""
        _ = history_feedback
        prompt_cfg = get_settings().prompts
        eps = search_space().get("execution_provider") or (get_settings().preferred_execution_provider,)
        ep = str(eps[0])
        if summary.node_count <= prompt_cfg.tiny_graph_max_nodes:
            strategy, opt, intra, rationale = (
                "baseline",
                "disable",
                1,
                "Tiny graph; disable ORT opts and use single thread to minimize overhead.",
            )
        elif summary.op_counts.get("Conv", 0) >= 1:
            strategy, opt, intra, rationale = (
                "ort_extended",
                "extended",
                2,
                "Convolutional graph benefits from extended ORT fusions with 2 threads.",
            )
        else:
            strategy, opt, intra, rationale = (
                "ort_all",
                "all",
                4,
                "Generic graph; enable all ORT graph optimizations with 4 threads.",
            )
        return proposal_from_dict(
            {
                "strategy": strategy,
                "config": _default_config(opt, execution_provider=ep, intra_op_num_threads=intra),
                "rationale": rationale,
                "source": self.name,
            }
        )


class PromptRulesClient:
    """Deterministic non-LLM baseline encoding SYSTEM_PROMPT compiler rules via ranked candidates."""

    name = "prompt_rules"

    _STRATEGY_FOR_OPT: dict[str, str] = {
        "disable": "baseline",
        "basic": "ort_basic",
        "extended": "ort_extended",
        "all": "ort_all",
    }

    def _build_candidates(
        self,
        summary: GraphSummary,
    ) -> list[tuple[str, dict[str, Any], list[str], str]]:
        prompt_cfg = get_settings().prompts
        eps = search_space().get("execution_provider") or (get_settings().preferred_execution_provider,)
        ep = str(eps[0])
        gflops = (summary.estimated_flops or 0) / 1e9 if summary.estimated_flops is not None else 0.0
        has_depthwise = int(summary.motifs.get("depthwise_conv_count", 0) or 0) > 0
        has_attention = int(summary.motifs.get("matmul_softmax_adjacent", 0) or 0) > 0
        has_conv = summary.op_counts.get("Conv", 0) > 0
        has_bn = summary.op_counts.get("BatchNormalization", 0) > 0
        has_matmul = (summary.op_counts.get("MatMul", 0) + summary.op_counts.get("Gemm", 0)) > 0
        has_sensitive = (
            has_attention
            or summary.op_counts.get("Softmax", 0) > 0
            or summary.op_counts.get("Sigmoid", 0) > 0
        )

        if summary.node_count <= prompt_cfg.tiny_graph_max_nodes or (
            summary.estimated_flops is not None and gflops < prompt_cfg.tiny_model_gflops
        ):
            intra_primary = 1 if summary.node_count <= prompt_cfg.tiny_graph_max_nodes else 2
        else:
            intra_primary = 4

        base_passes = ["onnx_shape_infer"]
        if has_conv and has_bn:
            base_passes.append("fuse_bn_into_conv")

        opt_order = (
            ["basic", "disable", "extended", "all"]
            if (has_depthwise or has_attention)
            else ["extended", "all", "basic", "disable"]
        )

        candidates: list[tuple[str, dict[str, Any], list[str], str]] = []

        def _append(opt: str, precision: str, intra: int, mode: str, mem: bool, why: str) -> None:
            passes = list(base_passes)
            if precision == "int8_dynamic" and has_sensitive and "exclude_sensitive_quant_nodes" not in passes:
                passes.append("exclude_sensitive_quant_nodes")
            cfg = {
                "execution_provider": ep,
                "graph_optimization_level": opt,
                "precision": precision,
                "execution_mode": mode,
                "intra_op_num_threads": intra,
                "inter_op_num_threads": 1,
                "enable_mem_pattern": mem,
            }
            canon, resolved_name, _ = canonicalize_config(cfg, strategy_name=self._STRATEGY_FOR_OPT[opt])
            candidates.append((resolved_name, canon, passes, why))

        _append(opt_order[0], "fp32", intra_primary, "sequential", True, "Deterministic rule: match opt level and thread tier to graph motifs.")
        if has_matmul or has_conv:
            quant_opt = "basic" if (has_depthwise or has_attention) else "extended"
            _append(quant_opt, "int8_dynamic", intra_primary, "sequential", True, "Deterministic rule: test dynamic INT8 on heavy linear/conv ops.")
        if gflops > prompt_cfg.heavy_model_gflops:
            _append(opt_order[0], "fp32", 8, "sequential", True, "Deterministic rule: test 8 threads for heavy compute workload.")
        for opt in opt_order[1:]:
            _append(opt, "fp32", intra_primary, "sequential", True, "Deterministic rule: explore next allowlisted graph optimization level.")
        for intra in (4, 2, 8, 1):
            _append(opt_order[0], "fp32", intra, "sequential", True, "Deterministic rule: sweep allowlisted intra-op thread count.")
        for opt in opt_order:
            _append(opt, "int8_dynamic", intra_primary, "sequential", False, "Deterministic rule: fallback exploration variant.")
        return candidates

    def propose(
        self,
        summary: GraphSummary,
        *,
        history_feedback: list[dict[str, Any]] | None = None,
    ) -> LlmProposal:
        """Select the highest-ranked untested configuration matching compiler rules."""
        t0 = time.perf_counter()
        candidates = self._build_candidates(summary)
        seen = history_canonical_keys(history_feedback, model_sha256=summary.sha256)
        chosen = next(
            (cand for cand in candidates if json.dumps(cand[1], sort_keys=True, separators=(",", ":")) not in seen),
            candidates[0],
        )
        return proposal_from_dict(
            {
                "strategy": chosen[0],
                "passes": chosen[2],
                "config": chosen[1],
                "rationale": chosen[3],
                "source": self.name,
            },
            decision_ms=(time.perf_counter() - t0) * 1000.0,
            attempts=1,
            first_try_valid=True,
        )


class MockLlmClient:
    """Deterministic advisor used in unit tests."""

    name = "mock"

    def __init__(
        self,
        proposal: dict[str, Any] | None = None,
        *,
        sequence: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        default_prop = {
            "strategy": "baseline",
            "config": _default_config("disable", intra_op_num_threads=2),
            "rationale": "mock default: keep ORT graph opts off",
            "source": "mock",
        }
        self._sequence = [dict(item) for item in sequence] if sequence else [dict(proposal or default_prop)]
        self._idx = 0

    def propose(
        self,
        summary: GraphSummary,
        *,
        history_feedback: list[dict[str, Any]] | None = None,
    ) -> LlmProposal:
        """Return the configured mock proposal (or next sequence item) validated through the schema gate."""
        _ = summary, history_feedback
        payload = self._sequence[min(self._idx, len(self._sequence) - 1)]
        self._idx += 1
        return proposal_from_dict(dict(payload))


class OpenAIChatAdvisor:
    """Shared Template Method advisor for OpenAI-compatible HTTP chat clients (DRY/SOLID)."""

    name = "openai_chat"
    _error_label = "OpenAIChatAdvisor"
    _response_format: dict[str, Any] | None = {"type": "json_object"}
    _default_max_attempts: int = 2

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        max_attempts: int | None = None,
        system_prompt: str | None = None,
        prompt_variant: str = "full",
        max_prompt_chars: int = DEFAULT_PROMPT_MAX_CHARS,
        strict_prompt_budget: bool = False,
        include_int8_static: bool | None = True,
        transport: OpenAICompatibleTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = _resolve_default_api_key(api_key)
        self.max_attempts = max(1, max_attempts or self._default_max_attempts)
        self.prompt_variant = prompt_variant
        self.system_prompt = system_prompt if system_prompt is not None else build_system_prompt(prompt_variant)
        self.max_prompt_chars = max_prompt_chars
        self.strict_prompt_budget = strict_prompt_budget
        self.include_int8_static = include_int8_static
        self._transport = transport

    def _chat(self, *, system_msg: str, user_msg: str) -> tuple[str, dict[str, Any]]:
        if self._transport is not None:
            return self._transport.chat(
                system_msg=system_msg,
                user_msg=user_msg,
                temperature=0.0,
                response_format=self._response_format,
            )
        return _openai_compatible_chat(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            system_msg=system_msg,
            user_msg=user_msg,
            temperature=0.0,
            response_format=self._response_format,
        )

    def propose(
        self,
        summary: GraphSummary,
        *,
        history_feedback: list[dict[str, Any]] | None = None,
    ) -> LlmProposal:
        """Build budgeted prompt, call OpenAI-compatible endpoint with schema retries, and return LlmProposal."""
        report = build_prompt_report(
            summary,
            history_feedback=history_feedback,
            max_chars=self.max_prompt_chars,
            variant=self.prompt_variant,
            include_int8_static=self.include_int8_static,
            strict=self.strict_prompt_budget,
        )
        prompt = str(report["prompt"])
        if "qwen3" in self.model.lower():
            prompt = f"{prompt}\n/no_think"
        t0 = time.perf_counter()
        last_err: Exception | None = None
        last_raw = ""
        for attempt in range(1, self.max_attempts + 1):
            extra = "" if attempt == 1 else f"\nPrevious output failed validation: {last_err}. Return valid JSON only."
            raw, usage = self._chat(system_msg=self.system_prompt, user_msg=prompt + extra)
            last_raw = raw
            try:
                parsed = _extract_json_object(raw)
                parsed.setdefault("source", f"{self.name}:{self.model}")
                return proposal_from_dict(
                    parsed,
                    raw_reply=raw,
                    decision_ms=(time.perf_counter() - t0) * 1000.0,
                    attempts=attempt,
                    first_try_valid=(attempt == 1),
                    response_model=usage.get("_response_model"),
                    prompt_text=prompt,
                    prompt_chars=int(report["char_count"]),
                    prompt_budget_satisfied=bool(report["budget_satisfied"]),
                )
            except Exception as exc:
                last_err = exc
        raise SchemaError(
            f"{self._error_label} failed after {self.max_attempts} attempts: {last_err} | raw={last_raw!r}"
        )


class UnconstrainedLlmClient(OpenAIChatAdvisor):
    """Unconstrained text prompting + post-generation validation & retries."""

    name = "unconstrained_llm"
    _error_label = "Unconstrained LLM"
    _response_format = None

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_retries: int = 2,
        system_prompt: str | None = None,
        prompt_variant: str = "full",
        max_prompt_chars: int = DEFAULT_PROMPT_MAX_CHARS,
        strict_prompt_budget: bool = False,
        include_int8_static: bool | None = True,
    ) -> None:
        self.max_retries = max_retries
        super().__init__(
            model=model or os.environ.get("NNC_LLM_MODEL", "llama-3.1-8b-instant"),
            base_url=base_url or os.environ.get("NNC_LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
            api_key=api_key,
            max_attempts=max_retries + 1,
            system_prompt=system_prompt,
            prompt_variant=prompt_variant,
            max_prompt_chars=max_prompt_chars,
            strict_prompt_budget=strict_prompt_budget,
            include_int8_static=include_int8_static,
        )


class HostedStructuredLlmClient(OpenAIChatAdvisor):
    """OpenAI-compatible API client with structured JSON mode + deterministic gate."""

    name = "structured_api"
    _error_label = "HostedStructuredLlmClient"
    _response_format = {"type": "json_object"}
    _default_max_attempts = 2

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        system_prompt: str | None = None,
        prompt_variant: str = "full",
        max_prompt_chars: int = DEFAULT_PROMPT_MAX_CHARS,
        strict_prompt_budget: bool = False,
        include_int8_static: bool | None = True,
    ) -> None:
        super().__init__(
            model=model or os.environ.get("NNC_LLM_MODEL", "qwen3:8b"),
            base_url=base_url or os.environ.get("NNC_LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
            api_key=api_key,
            max_attempts=2,
            system_prompt=system_prompt,
            prompt_variant=prompt_variant,
            max_prompt_chars=max_prompt_chars,
            strict_prompt_budget=strict_prompt_budget,
            include_int8_static=include_int8_static,
        )


def _literal_from(values: list[Any] | tuple[Any, ...]) -> Any:
    from typing import Literal

    items = tuple(values)
    return Literal.__getitem__(items[0] if len(items) == 1 else items)


class ConstrainedOutlinesLlmClient:
    """Local FSM grammar-based logit-masked decoding using `outlines` + Pydantic."""

    name = "outlines_fsm"

    def __init__(
        self,
        *,
        model_name: str | None = None,
        backend: str = "transformers",
    ) -> None:
        self.model_name = model_name or os.environ.get(
            "NNC_OUTLINES_MODEL",
            get_settings().providers.outlines_default_model,
        )
        self.backend = backend
        self._generator: Any = None
        self._schema_cls: Any = None

    def _ensure_loaded(self) -> None:
        if self._generator is not None:
            return
        try:
            import outlines  # type: ignore[import-not-found]
            from pydantic import BaseModel, Field  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "ConstrainedOutlinesLlmClient requires 'outlines' and 'pydantic' installed"
            ) from exc

        space = search_space(available_only=True)
        EpLit = _literal_from(space["execution_provider"])
        OptLit = _literal_from(space["graph_optimization_level"])
        PrecLit = _literal_from(space["precision"])
        ModeLit = _literal_from(space["execution_mode"])
        IntraLit = _literal_from(space["intra_op_num_threads"])
        InterLit = _literal_from(space["inter_op_num_threads"])
        StratLit = _literal_from(sorted(ALLOWED_STRATEGY_NAMES))
        PassLit = _literal_from(ALLOWED_PASS_NAMES)

        class MultiDimConfigModel(BaseModel):
            execution_provider: EpLit  # type: ignore[valid-type]
            graph_optimization_level: OptLit  # type: ignore[valid-type]
            precision: PrecLit  # type: ignore[valid-type]
            execution_mode: ModeLit  # type: ignore[valid-type]
            intra_op_num_threads: IntraLit  # type: ignore[valid-type]
            inter_op_num_threads: InterLit  # type: ignore[valid-type]
            enable_mem_pattern: bool

        class ProposalModel(BaseModel):
            strategy: StratLit  # type: ignore[valid-type]
            passes: list[PassLit] = Field(default_factory=lambda: ["onnx_shape_infer"])  # type: ignore[valid-type]
            config: MultiDimConfigModel
            rationale: str = Field(min_length=5)
            source: str = Field(min_length=1)

        llm = (
            outlines.models.llamacpp(self.model_name)
            if self.backend == "llamacpp"
            else outlines.models.transformers(self.model_name)
        )
        self._schema_cls = ProposalModel
        self._generator = outlines.generate.json(llm, ProposalModel)

    def propose(
        self,
        summary: GraphSummary,
        *,
        history_feedback: list[dict[str, Any]] | None = None,
    ) -> LlmProposal:
        """Generate a grammar-constrained JSON proposal matching search_space()."""
        self._ensure_loaded()
        report = build_prompt_report(summary, history_feedback=history_feedback)
        prompt = f"{SYSTEM_PROMPT}\n\n{report['prompt']}"
        t0 = time.perf_counter()
        result = self._generator(prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = result.model_dump()
        payload["source"] = f"{self.name}:{self.model_name}"
        return proposal_from_dict(
            payload,
            raw_reply=result.model_dump_json(),
            decision_ms=elapsed_ms,
            attempts=1,
            first_try_valid=True,
            response_model=self.model_name,
            prompt_text=str(report["prompt"]),
            prompt_chars=int(report["char_count"]),
            prompt_budget_satisfied=bool(report["budget_satisfied"]),
        )


def _build_mock_from_env() -> MockLlmClient:
    raw = os.environ.get("NNC_LLM_PROPOSAL_JSON", "").strip()
    if not raw:
        return MockLlmClient()
    path = Path(raw)
    payload = json.loads(path.read_text(encoding="utf-8") if path.is_file() else raw)
    if not isinstance(payload, dict):
        raise SchemaError("NNC_LLM_PROPOSAL_JSON must be an object")
    return MockLlmClient(payload)


class AdvisorRegistry:
    """Extensible registry resolving Advisor factories by NNC_LLM_BACKEND name (OCP)."""

    def __init__(self, provider_registry: ProviderRegistry | None = None) -> None:
        self._provider_registry = provider_registry or DEFAULT_PROVIDER_REGISTRY
        self._factories: dict[str, Callable[[], Advisor]] = {}

    def register(self, name: str, factory: Callable[[], Advisor]) -> None:
        """Register an advisor factory by lowercase backend name."""
        self._factories[name.strip().lower()] = factory

    def build(self, backend: str | None = None) -> Advisor:
        """Instantiate an Advisor from explicit name or NNC_LLM_BACKEND env var."""
        default_backend = get_settings().providers.default_backend
        resolved = (os.environ.get("NNC_LLM_BACKEND", default_backend) if backend is None else backend).strip().lower()
        if not resolved:
            resolved = default_backend
        factory = self._factories.get(resolved)
        if factory is not None:
            return factory()
        if self._provider_registry.has_preset(resolved):
            base_url, model, api_key = self._provider_registry.resolve(resolved)
            return HostedStructuredLlmClient(model=model, base_url=base_url, api_key=api_key)
        raise SchemaError(
            f"unknown NNC_LLM_BACKEND {resolved!r}; registered={sorted(self._factories)} "
            f"or provider presets={list(self._provider_registry.preset_names())}"
        )


DEFAULT_ADVISOR_REGISTRY = AdvisorRegistry()
DEFAULT_ADVISOR_REGISTRY.register("heuristic", HeuristicLlmClient)
DEFAULT_ADVISOR_REGISTRY.register("prompt_rules", PromptRulesClient)
DEFAULT_ADVISOR_REGISTRY.register("mock", _build_mock_from_env)
DEFAULT_ADVISOR_REGISTRY.register("unconstrained", UnconstrainedLlmClient)
DEFAULT_ADVISOR_REGISTRY.register("structured_api", HostedStructuredLlmClient)
DEFAULT_ADVISOR_REGISTRY.register("outlines", ConstrainedOutlinesLlmClient)


def build_client() -> Advisor:
    """Build the active Advisor from NNC_LLM_BACKEND using DEFAULT_ADVISOR_REGISTRY."""
    return DEFAULT_ADVISOR_REGISTRY.build()
