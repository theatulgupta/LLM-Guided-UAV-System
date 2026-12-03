"""Modular SOLID pipeline: telemetry, dtype input builders, constraints, persistence, and runner."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any, Literal, Protocol
import uuid

import numpy as np
import onnx

from compiler.config import get_settings
from compiler.evaluation.fidelity import compare_outputs_multi
from compiler.evaluation.memory import measure_peak_rss_isolated
from compiler.graph.graph_loader import LoadedGraph, load_graph
from compiler.graph.graph_summary import GraphSummary, summarize_graph
from compiler.history import append_history, new_run_record, write_run_json
from compiler.llm.recommendation_engine import Recommendation, load_recent_history, recommend_strategy
from compiler.optimization.passes import apply_strategy
from compiler.optimization.quantizer import (
    DEFAULT_QUANTIZER_REGISTRY,
    QuantizationContext,
    QuantizerRegistry,
)
from compiler.strategies import Strategy
from compiler.telemetry import TelemetrySampler, host_load_snapshot
from compiler.utils import utc_now_iso
from nnc.backends import DEFAULT_BACKEND_REGISTRY, Backend, BackendRegistry, BackendSkip, CompiledModel
from nnc.probe import probe_host_light

BackendName = str | Literal["ort_cpu", "ort", "tensorrt"]
TensorGenerator = Callable[[list[int], np.random.Generator], np.ndarray]


class InputSpecError(ValueError):
    """Raised when an input tensor has unsupported dtype or unspecified dynamic non-batch dims."""


def get_backend(name: BackendName) -> Backend:
    """Resolve a registered execution Backend instance by name via DEFAULT_BACKEND_REGISTRY."""
    return DEFAULT_BACKEND_REGISTRY.get(name)


class HostTelemetryCollector:
    """Collects process RSS, peak RSS, host load average, and CPU frequency snapshots (SRP)."""

    @staticmethod
    def read_rss_mb() -> float | None:
        """Read current process resident set size (VmRSS) in MB from /proc/self/status."""
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(int(parts[1]) / 1024.0)
        except Exception:
            return None
        return None

    @staticmethod
    def peak_rss_mb() -> float | None:
        """Read process-lifetime high-water RSS (ru_maxrss) in MB."""
        try:
            val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
            return val if val > 0 else None
        except Exception:
            return None

    @staticmethod
    def host_load_snapshot() -> dict[str, Any]:
        """Capture OS load averages, CPU frequencies, temperatures, and memory via compiler.telemetry."""
        return host_load_snapshot()


def _read_rss_mb() -> float | None:
    return HostTelemetryCollector.read_rss_mb()


def _peak_rss_mb() -> float | None:
    return HostTelemetryCollector.peak_rss_mb()


def _host_load_snapshot() -> dict[str, Any]:
    return HostTelemetryCollector.host_load_snapshot()


class OrtInputFeedBuilder:
    """Extensible synthetic ONNX Runtime feed builder validating dtypes and non-batch dims (OCP)."""

    def __init__(self) -> None:
        self._generators: dict[str, TensorGenerator] = {}
        self.register_dtype("tensor(float)", lambda shape, rng: rng.standard_normal(shape).astype(np.float32))
        self.register_dtype("tensor(float16)", lambda shape, rng: rng.standard_normal(shape).astype(np.float16))
        self.register_dtype("tensor(double)", lambda shape, rng: rng.standard_normal(shape).astype(np.float64))
        self.register_dtype("tensor(int64)", lambda shape, rng: rng.integers(0, 10, size=shape, dtype=np.int64))
        self.register_dtype("tensor(int32)", lambda shape, rng: rng.integers(0, 10, size=shape, dtype=np.int32))
        self.register_dtype("tensor(bool)", lambda shape, rng: rng.integers(0, 2, size=shape, dtype=bool))

    def register_dtype(self, ort_type: str, generator: TensorGenerator) -> None:
        """Register a synthetic tensor generator for an ORT input type string."""
        self._generators[ort_type] = generator

    def make_tensor(self, ort_type: str, shape: list[int], rng: np.random.Generator) -> np.ndarray:
        """Generate a synthetic input tensor for `ort_type`, raising InputSpecError if unsupported."""
        gen = self._generators.get(ort_type)
        if gen is None:
            raise InputSpecError(f"unsupported ONNX input tensor type {ort_type!r}")
        return gen(shape, rng)

    def build_feeds(
        self,
        compiled: CompiledModel,
        model: onnx.ModelProto,
        rng: np.random.Generator,
        *,
        input_shapes: dict[str, list[int]] | None = None,
    ) -> dict[str, np.ndarray]:
        """Construct input feeds for all non-initializer session inputs."""
        inits = {item.name for item in model.graph.initializer}
        feeds: dict[str, np.ndarray] = {}
        for item in compiled.session.get_inputs():
            if item.name in inits:
                continue
            shape = self._resolve_shape(item, input_shapes)
            feeds[item.name] = self.make_tensor(str(item.type), shape, rng)
        return feeds

    @staticmethod
    def _resolve_shape(item: Any, input_shapes: dict[str, list[int]] | None) -> list[int]:
        if input_shapes and item.name in input_shapes:
            shape = [int(d) for d in input_shapes[item.name]]
            if not shape or any(d <= 0 for d in shape):
                raise InputSpecError(f"invalid override input_shapes[{item.name!r}]={shape!r}")
            return shape
        shape: list[int] = []
        for idx, dim in enumerate(item.shape):
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            elif idx == 0:
                shape.append(1)
            else:
                raise InputSpecError(
                    f"dynamic non-batch dimension at axis {idx} for input {item.name!r} "
                    f"(shape={item.shape!r}); supply explicit input_shapes"
                )
        return shape


DEFAULT_INPUT_FEED_BUILDER = OrtInputFeedBuilder()


def _tensor_for_ort_type(ort_type: str, shape: list[int], rng: np.random.Generator) -> np.ndarray:
    return DEFAULT_INPUT_FEED_BUILDER.make_tensor(ort_type, shape, rng)


def _input_feeds(
    compiled: CompiledModel,
    model: onnx.ModelProto,
    rng: np.random.Generator,
    *,
    input_shapes: dict[str, list[int]] | None = None,
) -> dict[str, np.ndarray]:
    return DEFAULT_INPUT_FEED_BUILDER.build_feeds(compiled, model, rng, input_shapes=input_shapes)


input_feeds = _input_feeds


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    if not ordered:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}

    arr = np.asarray(ordered, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0], method="linear")
    return {
        "mean": float(np.mean(arr)),
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    }


class ConstraintEvaluator:
    """Evaluates compile, latency SLA, and numerical fidelity acceptance criteria (SRP)."""

    @staticmethod
    def evaluate(
        *,
        compile_ok: bool,
        p95_latency_ms: float | None,
        fidelity: dict[str, Any] | None,
        fidelity_checked: bool = True,
        min_cosine: float = 0.99,
        max_latency_ms: float | None = None,
        enforce_constraints: bool = False,
    ) -> dict[str, Any]:
        """Return structured constraint pass/fail status and specific violation tags."""
        if not enforce_constraints:
            return {
                "enforced": False,
                "ok": None,
                "min_cosine": min_cosine,
                "max_latency_ms": max_latency_ms,
                "violations": [],
            }

        violations: list[str] = []
        if not compile_ok:
            violations.append("compile_failed")
        if p95_latency_ms is None or not math.isfinite(p95_latency_ms) or p95_latency_ms <= 0:
            violations.append("inference_unavailable")
        elif max_latency_ms is not None and p95_latency_ms > max_latency_ms:
            violations.append("max_latency_ms_exceeded")

        if fidelity_checked:
            if not isinstance(fidelity, dict):
                violations.append("fidelity_unavailable")
            else:
                cos_candidates = [
                    float(fidelity[k])
                    for k in ("min_cosine_similarity", "min_output_cosine_similarity", "cosine_similarity")
                    if isinstance(fidelity.get(k), (int, float)) and math.isfinite(float(fidelity[k]))
                ]
                if not cos_candidates:
                    violations.append("fidelity_unavailable")
                elif min(cos_candidates) < min_cosine:
                    violations.append("min_cosine_similarity_not_met")

        return {
            "enforced": True,
            "ok": len(violations) == 0,
            "min_cosine": min_cosine,
            "max_latency_ms": max_latency_ms,
            "violations": violations,
        }


def evaluate_constraints(
    *,
    compile_ok: bool,
    p95_latency_ms: float | None,
    fidelity: dict[str, Any] | None,
    fidelity_checked: bool = True,
    min_cosine: float = 0.99,
    max_latency_ms: float | None = None,
    enforce_constraints: bool = False,
) -> dict[str, Any]:
    """Evaluate candidate acceptance against compilation, fidelity, and latency gates."""
    return ConstraintEvaluator.evaluate(
        compile_ok=compile_ok,
        p95_latency_ms=p95_latency_ms,
        fidelity=fidelity,
        fidelity_checked=fidelity_checked,
        min_cosine=min_cosine,
        max_latency_ms=max_latency_ms,
        enforce_constraints=enforce_constraints,
    )


class RunRepository(Protocol):
    """Persistence contract for persisting benchmark run records (DIP)."""

    def load_history(self, *, model_sha256: str) -> list[dict[str, Any]]:
        """Load recent historical records for the specified model digest."""

    def save(self, record: dict[str, Any]) -> None:
        """Persist a completed run record."""


class JsonRunRepository:
    """Filesystem-backed repository writing per-run JSON files and history.jsonl."""

    def __init__(self, results_dir: Path | None) -> None:
        self.results_dir = results_dir

    def load_history(self, *, model_sha256: str) -> list[dict[str, Any]]:
        """Load recent matching records from `history.jsonl` if `results_dir` is configured."""
        return load_recent_history(self.results_dir, model_sha256=model_sha256)

    def save(self, record: dict[str, Any]) -> None:
        """Persist per-run artifact and append to `history.jsonl` when `results_dir` is set."""
        if self.results_dir is None:
            return
        run_path = self.results_dir / "runs" / f"{record['run_id']}.json"
        write_run_json(run_path, record)
        append_history(self.results_dir / "history.jsonl", record)


def _persist(record: dict[str, Any], results_dir: Path | None) -> None:
    JsonRunRepository(results_dir).save(record)


class CompilerPipeline:
    """Cohesive SOLID orchestrator connecting graph analysis, advisors, optimization, and backends."""

    def __init__(
        self,
        *,
        backend_registry: BackendRegistry | None = None,
        quantizer_registry: QuantizerRegistry | None = None,
        feed_builder: OrtInputFeedBuilder | None = None,
        telemetry: HostTelemetryCollector | None = None,
    ) -> None:
        self._backends = backend_registry or DEFAULT_BACKEND_REGISTRY
        self._quantizers = quantizer_registry or DEFAULT_QUANTIZER_REGISTRY
        self._feeds = feed_builder or DEFAULT_INPUT_FEED_BUILDER
        self._telemetry = telemetry or HostTelemetryCollector()

    @staticmethod
    def _build_strategy_telemetry(
        recommendation: Recommendation,
        *,
        strategy_name: str | None,
        strategy_obj: Strategy | None,
    ) -> dict[str, Any]:
        strategy_dict = recommendation.to_dict()
        strategy_dict["llm_chosen_eval"] = (
            not recommendation.fallback_triggered
            and strategy_name is None
            and strategy_obj is None
            and recommendation.source not in {"override", "heuristic", "prompt_rules"}
        )
        prop = recommendation.proposal
        for key, value in (
            ("prompt_chars", prop.prompt_chars),
            ("prompt_budget_satisfied", prop.prompt_budget_satisfied),
            ("response_model", prop.response_model),
            ("prompt_text", prop.prompt_text),
        ):
            if value is not None:
                strategy_dict[key] = value
        return strategy_dict

    def _compile_candidate(
        self,
        *,
        backend: Backend,
        loaded: LoadedGraph,
        strategy: Strategy,
        seed: int,
        calibration_images: list[Path | str] | None,
        calibration_samples: list[np.ndarray] | None,
        input_shapes: dict[str, list[int]] | None,
    ) -> tuple[CompiledModel | None, onnx.ModelProto, bytes, dict[str, Any], float, str | None, dict[str, np.ndarray] | None]:
        optimized = loaded.model
        prepared_bytes = loaded.bytes
        qinfo: dict[str, Any] = {
            "precision_requested": strategy.precision,
            "precision_effective": strategy.precision,
            "quantized_op_count": 0,
        }
        compiled: CompiledModel | None = None
        compile_error: str | None = None
        trial_feeds: dict[str, np.ndarray] | None = None

        t0 = time.perf_counter()
        try:
            optimized = apply_strategy(loaded.model, strategy, verify_contracts=True)
            optimized_bytes = optimized.SerializeToString()
            q_ctx = QuantizationContext(
                calibration_samples=calibration_samples,
                calibration_images=calibration_images,
                exclude_sensitive_nodes=("exclude_sensitive_quant_nodes" in strategy.passes),
                execution_provider=strategy.execution_provider,
            )
            prepared_bytes, raw_qinfo = self._quantizers.quantize_with_info(
                optimized_bytes,
                strategy.precision,
                q_ctx,
            )
            qinfo = dict(raw_qinfo)
            compiled = backend.compile_strategy(prepared_bytes, strategy)
            trial_feeds = self._feeds.build_feeds(
                compiled,
                optimized,
                np.random.default_rng(seed),
                input_shapes=input_shapes,
            )
            backend.infer(compiled, trial_feeds)
        except Exception as exc:  # noqa: BLE001 — persist failure explicitly
            compile_error = f"{type(exc).__name__}: {exc}"
            compiled = None
        compile_ms = (time.perf_counter() - t0) * 1000.0
        return compiled, optimized, prepared_bytes, qinfo, compile_ms, compile_error, trial_feeds

    def _measure_fidelity(
        self,
        *,
        backend: Backend,
        loaded: LoadedGraph,
        optimized: onnx.ModelProto,
        compiled: CompiledModel,
        fidelity_samples: int,
        fidelity_feeds: list[dict[str, np.ndarray]] | None,
        fidelity_source: str | None,
        input_shapes: dict[str, list[int]] | None,
        seed: int,
    ) -> tuple[dict[str, Any] | None, str | None]:
        if not backend.supports_fidelity_reference:
            return None, None
        try:
            ref = backend.compile(loaded.model.SerializeToString(), graph_opt="disable")
            if fidelity_feeds is not None:
                feeds_list = fidelity_feeds
                input_source = fidelity_source or "representative"
            else:
                fid_rng = np.random.default_rng(seed)
                n_samples = max(1, int(fidelity_samples))
                feeds_list = [
                    self._feeds.build_feeds(compiled, optimized, fid_rng, input_shapes=input_shapes)
                    for _ in range(n_samples)
                ]
                input_source = fidelity_source or "synthetic"
            ref_outs_list = [backend.infer(ref, f) for f in feeds_list]
            cand_outs_list = [backend.infer(compiled, f) for f in feeds_list]
            fidelity = compare_outputs_multi(ref_outs_list, cand_outs_list)
            fidelity["input_source"] = input_source
            fidelity["seed"] = seed
            return fidelity, None
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"

    def _measure_latency(
        self,
        *,
        backend: Backend,
        compiled: CompiledModel,
        optimized: onnx.ModelProto,
        input_shapes: dict[str, list[int]] | None,
        warmup: int,
        iters: int,
        seed: int,
        telemetry: str = "auto",
        sustained_s: float = 0.0,
    ) -> tuple[dict[str, float], int, int, dict[str, Any]]:
        rng = np.random.default_rng(seed)
        feeds = self._feeds.build_feeds(compiled, optimized, rng, input_shapes=input_shapes)
        warmup_iters = max(0, int(warmup))
        measured_iters = max(1, int(iters))
        for _ in range(warmup_iters):
            backend.infer(compiled, feeds)

        samples: list[float] = []
        with TelemetrySampler(source=telemetry) as sampler:
            deadline = (time.perf_counter() + float(sustained_s)) if sustained_s and sustained_s > 0 else None
            while len(samples) < measured_iters or (deadline is not None and time.perf_counter() < deadline):
                t1 = time.perf_counter()
                backend.infer(compiled, feeds)
                samples.append((time.perf_counter() - t1) * 1000.0)
        return _latency_stats(samples), warmup_iters, len(samples), sampler.summary()

    def run(
        self,
        model_path: Path,
        *,
        backend_name: BackendName = "ort_cpu",
        strategy_name: str | None = None,
        strategy_obj: Strategy | None = None,
        client: Any = None,
        fallback_on_error: bool = False,
        check_fidelity: bool = True,
        fidelity_samples: int | None = None,
        fidelity_feeds: list[dict[str, np.ndarray]] | None = None,
        fidelity_source: str | None = None,
        calibration_images: list[Path | str] | None = None,
        calibration_samples: list[np.ndarray] | None = None,
        input_shapes: dict[str, list[int]] | None = None,
        min_cosine: float | None = None,
        max_latency_ms: float | None = None,
        enforce_constraints: bool | None = None,
        warmup: int | None = None,
        iters: int | None = None,
        seed: int | None = None,
        results_dir: Path | None = None,
        repository: RunRepository | None = None,
        model_kind: str = "onnx",
        telemetry: str = "auto",
        sustained_s: float = 0.0,
        cpu_affinity: Sequence[int] | None = None,
        measure_memory: bool = False,
        history_feedback: list[dict[str, Any]] | None = None,
        dedup: bool = True,
    ) -> dict[str, Any]:
        """Run full recommend -> pass/quantize -> compile -> fidelity -> benchmark pipeline."""
        prev_affinity = None
        if cpu_affinity and hasattr(os, "sched_setaffinity"):
            try:
                prev_affinity = os.sched_getaffinity(0)
                os.sched_setaffinity(0, set(int(c) for c in cpu_affinity))
            except OSError:
                prev_affinity = None

        try:
            return self._run_locked(
                model_path,
                backend_name=backend_name,
                strategy_name=strategy_name,
                strategy_obj=strategy_obj,
                client=client,
                fallback_on_error=fallback_on_error,
                check_fidelity=check_fidelity,
                fidelity_samples=fidelity_samples,
                fidelity_feeds=fidelity_feeds,
                fidelity_source=fidelity_source,
                calibration_images=calibration_images,
                calibration_samples=calibration_samples,
                input_shapes=input_shapes,
                min_cosine=min_cosine,
                max_latency_ms=max_latency_ms,
                enforce_constraints=enforce_constraints,
                warmup=warmup,
                iters=iters,
                seed=seed,
                results_dir=results_dir,
                repository=repository,
                model_kind=model_kind,
                telemetry=telemetry,
                sustained_s=sustained_s,
                measure_memory=measure_memory,
                history_feedback=history_feedback,
                dedup=dedup,
            )
        finally:
            if prev_affinity is not None and hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, prev_affinity)
                except OSError:
                    pass

    def _run_locked(
        self,
        model_path: Path,
        *,
        backend_name: BackendName = "ort_cpu",
        strategy_name: str | None = None,
        strategy_obj: Strategy | None = None,
        client: Any = None,
        fallback_on_error: bool = False,
        check_fidelity: bool = True,
        fidelity_samples: int | None = None,
        fidelity_feeds: list[dict[str, np.ndarray]] | None = None,
        fidelity_source: str | None = None,
        calibration_images: list[Path | str] | None = None,
        calibration_samples: list[np.ndarray] | None = None,
        input_shapes: dict[str, list[int]] | None = None,
        min_cosine: float | None = None,
        max_latency_ms: float | None = None,
        enforce_constraints: bool | None = None,
        warmup: int | None = None,
        iters: int | None = None,
        seed: int | None = None,
        results_dir: Path | None = None,
        repository: RunRepository | None = None,
        model_kind: str = "onnx",
        telemetry: str = "auto",
        sustained_s: float = 0.0,
        measure_memory: bool = False,
        history_feedback: list[dict[str, Any]] | None = None,
        dedup: bool = True,
    ) -> dict[str, Any]:
        cfg = get_settings()
        eff_fid_samples = cfg.benchmark.fidelity_samples if fidelity_samples is None else fidelity_samples
        eff_min_cos = cfg.constraints.min_cosine if min_cosine is None else min_cosine
        eff_enforce = cfg.constraints.enforce_constraints if enforce_constraints is None else enforce_constraints
        eff_warmup = cfg.benchmark.warmup_iterations if warmup is None else warmup
        eff_iters = cfg.benchmark.measured_iterations if iters is None else iters
        eff_seed = cfg.benchmark.seed if seed is None else seed

        repo: RunRepository = repository or JsonRunRepository(results_dir)
        rss_before = self._telemetry.read_rss_mb()
        load_before = self._telemetry.host_load_snapshot()

        try:
            loaded = load_graph(model_path, check=True)
        except Exception as exc:  # noqa: BLE001
            loaded = load_graph(model_path, check=False)
            summary = summarize_graph(loaded)
            constraints = ConstraintEvaluator.evaluate(
                compile_ok=False,
                p95_latency_ms=None,
                fidelity=None,
                fidelity_checked=check_fidelity,
                min_cosine=eff_min_cos,
                max_latency_ms=max_latency_ms,
                enforce_constraints=eff_enforce,
            )
            record = new_run_record(
                run_id=str(uuid.uuid4()),
                model={
                    "path": str(model_path),
                    "sha256": loaded.sha256,
                    "kind": model_kind,
                    "opset": loaded.opset,
                    "model_size_mb": round(len(loaded.bytes) / (1024.0 * 1024.0), 4),
                },
                graph=summary.to_dict(),
                backend=backend_name,
                strategy={"strategy": strategy_name or "baseline", "rationale": "load failed before recommend", "source": "pipeline"},
                compile={"ok": False, "ms": None, "error": f"{type(exc).__name__}: {exc}"},
                benchmark=None,
                constraints=constraints,
                constraint_ok=constraints["ok"],
                skip=None,
            )
            repo.save(record)
            return record

        summary: GraphSummary = summarize_graph(loaded)
        loaded_history = repo.load_history(model_sha256=loaded.sha256) if history_feedback is None else history_feedback
        t_rec0 = time.perf_counter()
        recommendation = recommend_strategy(
            summary,
            client=client,
            override=strategy_name,
            override_strategy=strategy_obj,
            history_feedback=loaded_history,
            fallback_on_error=fallback_on_error,
            max_dedup_retries=1 if dedup else 0,
        )
        recommend_ms = (time.perf_counter() - t_rec0) * 1000.0
        strategy = recommendation.strategy

        host = probe_host_light()
        backend = self._backends.get(backend_name)
        available, skip_reason = backend.available()
        model_size_mb = round(len(loaded.bytes) / (1024.0 * 1024.0), 4)

        record: dict[str, Any] = new_run_record(
            run_id=str(uuid.uuid4()),
            model={
                "path": str(model_path),
                "sha256": loaded.sha256,
                "kind": model_kind,
                "opset": loaded.opset,
                "model_size_mb": model_size_mb,
            },
            graph=summary.to_dict(),
            backend=backend.name,
            strategy=self._build_strategy_telemetry(
                recommendation,
                strategy_name=strategy_name,
                strategy_obj=strategy_obj,
            ),
            host={
                "machine": host["platform"]["machine"],
                "python": host["platform"]["python"],
                "nvidia": host["nvidia"],
                "jetson": host["jetson"],
                "loadavg": load_before["loadavg"],
                "cpu_freq_mhz": load_before["cpu_freq_mhz"],
            },
            timing={"recommend_ms": recommend_ms},
        )

        if not available:
            skip = BackendSkip(backend=backend.name, reason=skip_reason or "unavailable")
            constraints = ConstraintEvaluator.evaluate(
                compile_ok=False,
                p95_latency_ms=None,
                fidelity=None,
                fidelity_checked=check_fidelity,
                min_cosine=eff_min_cos,
                max_latency_ms=max_latency_ms,
                enforce_constraints=eff_enforce,
            )
            record["compile"] = {"ok": False, "ms": None, "error": None}
            record["benchmark"] = None
            record["constraints"] = constraints
            record["constraint_ok"] = constraints["ok"]
            record["skip"] = skip.to_dict()
            repo.save(record)
            return record

        compiled, optimized, prepared_bytes, qinfo, compile_ms, compile_error, trial_feeds = self._compile_candidate(
            backend=backend,
            loaded=loaded,
            strategy=strategy,
            seed=eff_seed,
            calibration_images=calibration_images,
            calibration_samples=calibration_samples,
            input_shapes=input_shapes,
        )
        compiled_size_mb = round(len(prepared_bytes) / (1024.0 * 1024.0), 4)
        quantized_op_count = int(qinfo.get("quantized_op_count", 0))
        precision_effective = str(qinfo.get("precision_effective", strategy.precision))

        if compiled is None:
            constraints = ConstraintEvaluator.evaluate(
                compile_ok=False,
                p95_latency_ms=None,
                fidelity=None,
                fidelity_checked=check_fidelity,
                min_cosine=eff_min_cos,
                max_latency_ms=max_latency_ms,
                enforce_constraints=eff_enforce,
            )
            record["compile"] = {"ok": False, "ms": compile_ms, "error": compile_error, "quantization": qinfo}
            record["benchmark"] = None
            record["constraints"] = constraints
            record["constraint_ok"] = constraints["ok"]
            record["skip"] = None
            repo.save(record)
            return record

        fidelity, fidelity_error = (None, None)
        if check_fidelity:
            fidelity, fidelity_error = self._measure_fidelity(
                backend=backend,
                loaded=loaded,
                optimized=optimized,
                compiled=compiled,
                fidelity_samples=eff_fid_samples,
                fidelity_feeds=fidelity_feeds,
                fidelity_source=fidelity_source,
                input_shapes=input_shapes,
                seed=eff_seed,
            )

        latency, warmup_iters, measured_iters, tel_summary = self._measure_latency(
            backend=backend,
            compiled=compiled,
            optimized=optimized,
            input_shapes=input_shapes,
            warmup=eff_warmup,
            iters=eff_iters,
            seed=eff_seed,
            telemetry=telemetry,
            sustained_s=sustained_s,
        )
        rss_after = self._telemetry.read_rss_mb()
        load_after = self._telemetry.host_load_snapshot()
        rss_delta_mb = round(rss_after - rss_before, 4) if (rss_before is not None and rss_after is not None) else None
        lifetime_peak = self._telemetry.peak_rss_mb()
        peak_rss = lifetime_peak
        memory_iso: dict[str, Any] | None = None
        if measure_memory and backend.name == "ort_cpu" and trial_feeds is not None:
            compile_kwargs = {
                "graph_opt": strategy.ort_graph_opt,
                "execution_provider": strategy.execution_provider,
                "execution_mode": strategy.execution_mode,
                "intra_op_num_threads": strategy.intra_op_num_threads,
                "inter_op_num_threads": strategy.inter_op_num_threads,
                "enable_mem_pattern": strategy.enable_mem_pattern,
                "precision": strategy.precision,
            }
            memory_iso = measure_peak_rss_isolated(
                prepared_bytes,
                compile_kwargs,
                trial_feeds,
                runs=max(1, cfg.benchmark.isolated_rss_iters),
            )
            if memory_iso.get("ok"):
                peak_rss = float(memory_iso["peak_rss_mb"])

        mean = latency["mean"]
        record["compile"] = {
            "ok": True,
            "ms": compile_ms,
            "error": None,
            "providers": list(compiled.providers),
            "graph_opt": strategy.ort_graph_opt,
            "precision": strategy.precision,
            "precision_effective": precision_effective,
            "quantized_op_count": quantized_op_count,
            "quantization": qinfo,
            "passes": list(strategy.passes),
            "model_size_mb": model_size_mb,
            "compiled_size_mb": compiled_size_mb,
        }
        record["benchmark"] = {
            "warmup": warmup_iters,
            "warmup_iterations": warmup_iters,
            "iters": measured_iters,
            "measured_iterations": measured_iters,
            "latency_ms": latency,
            "mean_latency_ms": latency["mean"],
            "p50_latency_ms": latency["p50"],
            "p95_latency_ms": latency["p95"],
            "p99_latency_ms": latency["p99"],
            "throughput_ips": (1000.0 / mean) if mean > 0 else 0.0,
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "rss_delta_mb": rss_delta_mb,
            "peak_rss_mb": peak_rss,
            "process_lifetime_peak_rss_mb": lifetime_peak,
            "memory_isolated": memory_iso,
            "loadavg_before": load_before["loadavg"],
            "loadavg_after": load_after["loadavg"],
            "cpu_freq_mhz": load_after["cpu_freq_mhz"],
            "measured_at": utc_now_iso(),
        }
        record["telemetry"] = {"summary": tel_summary}
        record["host_load"] = {"before": load_before, "after": load_after}
        record["timing"] = {
            "recommend_ms": recommend_ms,
            "compile_ms": compile_ms,
            "warmup_iterations": warmup_iters,
            "measured_iterations": measured_iters,
            "mean_latency_ms": latency["mean"],
            "p50_latency_ms": latency["p50"],
            "p95_latency_ms": latency["p95"],
            "p99_latency_ms": latency["p99"],
        }
        if fidelity is not None:
            record["fidelity"] = fidelity
        elif fidelity_error is not None:
            record["fidelity_error"] = fidelity_error

        constraints = ConstraintEvaluator.evaluate(
            compile_ok=True,
            p95_latency_ms=latency["p95"],
            fidelity=fidelity,
            fidelity_checked=check_fidelity,
            min_cosine=eff_min_cos,
            max_latency_ms=max_latency_ms,
            enforce_constraints=eff_enforce,
        )
        record["constraints"] = constraints
        record["constraint_ok"] = constraints["ok"]
        record["skip"] = None
        repo.save(record)
        return record


DEFAULT_PIPELINE = CompilerPipeline()


def compile_and_benchmark(
    model_path: Path,
    *,
    backend_name: BackendName = "ort_cpu",
    strategy_name: str | None = None,
    strategy_obj: Strategy | None = None,
    client: Any = None,
    fallback_on_error: bool = False,
    check_fidelity: bool = True,
    fidelity_samples: int = 20,
    fidelity_feeds: list[dict[str, np.ndarray]] | None = None,
    fidelity_source: str | None = None,
    calibration_images: list[Path | str] | None = None,
    calibration_samples: list[np.ndarray] | None = None,
    input_shapes: dict[str, list[int]] | None = None,
    min_cosine: float = 0.99,
    max_latency_ms: float | None = None,
    enforce_constraints: bool = False,
    warmup: int = 10,
    iters: int = 50,
    seed: int = 0,
    results_dir: Path | None = None,
    model_kind: str = "onnx",
    telemetry: str = "auto",
    sustained_s: float = 0.0,
    cpu_affinity: Sequence[int] | None = None,
    measure_memory: bool = False,
    history_feedback: list[dict[str, Any]] | None = None,
    dedup: bool = True,
) -> dict[str, Any]:
    """Run the full compilation, fidelity check, and latency benchmark pipeline."""
    return DEFAULT_PIPELINE.run(
        model_path,
        backend_name=backend_name,
        strategy_name=strategy_name,
        strategy_obj=strategy_obj,
        client=client,
        fallback_on_error=fallback_on_error,
        check_fidelity=check_fidelity,
        fidelity_samples=fidelity_samples,
        fidelity_feeds=fidelity_feeds,
        fidelity_source=fidelity_source,
        calibration_images=calibration_images,
        calibration_samples=calibration_samples,
        input_shapes=input_shapes,
        min_cosine=min_cosine,
        max_latency_ms=max_latency_ms,
        enforce_constraints=enforce_constraints,
        warmup=warmup,
        iters=iters,
        seed=seed,
        results_dir=results_dir,
        model_kind=model_kind,
        telemetry=telemetry,
        sustained_s=sustained_s,
        cpu_affinity=cpu_affinity,
        measure_memory=measure_memory,
        history_feedback=history_feedback,
        dedup=dedup,
    )


def compile_and_benchmark_isolated(
    model_path: Path,
    *,
    backend_name: BackendName = "ort_cpu",
    strategy_name: str | None = None,
    strategy_obj: Strategy | None = None,
    check_fidelity: bool = True,
    fidelity_samples: int = 5,
    min_cosine: float = 0.99,
    max_latency_ms: float | None = None,
    enforce_constraints: bool = False,
    warmup: int = 10,
    iters: int = 50,
    seed: int = 0,
    calibration_images: list[Path | str] | None = None,
) -> dict[str, Any]:
    """Run compile_and_benchmark inside a fresh subprocess so peak_rss_mb is isolated."""
    payload = {
        "model_path": str(model_path),
        "backend_name": backend_name,
        "strategy_name": strategy_name,
        "strategy_obj": (
            {
                "name": strategy_obj.name,
                "config": strategy_obj.config_dict(),
                "passes": list(strategy_obj.passes),
            }
            if strategy_obj is not None
            else None
        ),
        "check_fidelity": check_fidelity,
        "fidelity_samples": fidelity_samples,
        "min_cosine": min_cosine,
        "max_latency_ms": max_latency_ms,
        "enforce_constraints": enforce_constraints,
        "warmup": warmup,
        "iters": iters,
        "seed": seed,
        "calibration_images": [str(p) for p in calibration_images] if calibration_images else None,
    }
    runner = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from compiler.pipeline import compile_and_benchmark\n"
        "from compiler.strategies import strategy_from_config\n"
        "args = json.loads(sys.argv[1])\n"
        "sobj = None\n"
        "if args['strategy_obj']:\n"
        "    s = args['strategy_obj']\n"
        "    sobj = strategy_from_config(s['name'], s['config'], passes=s['passes'], canonicalize=False, allow_default_threads=True)\n"
        "rec = compile_and_benchmark(\n"
        "    Path(args['model_path']),\n"
        "    backend_name=args['backend_name'],\n"
        "    strategy_name=args['strategy_name'],\n"
        "    strategy_obj=sobj,\n"
        "    check_fidelity=args['check_fidelity'],\n"
        "    fidelity_samples=args['fidelity_samples'],\n"
        "    min_cosine=args['min_cosine'],\n"
        "    max_latency_ms=args['max_latency_ms'],\n"
        "    enforce_constraints=args['enforce_constraints'],\n"
        "    warmup=args['warmup'],\n"
        "    iters=args['iters'],\n"
        "    seed=args['seed'],\n"
        "    calibration_images=args['calibration_images'],\n"
        ")\n"
        "print(json.dumps(rec))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", runner, json.dumps(payload)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def analyze_only(model_path: Path) -> tuple[Any, Any]:
    """Load an ONNX model and return (LoadedGraph, GraphSummary) without compiling."""
    loaded = load_graph(model_path)
    return loaded, summarize_graph(loaded)
