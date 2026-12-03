"""Prompts that constrain an LLM to the multi-dimensional strategy allowlist."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
from typing import Any

from compiler.config import get_settings
from compiler.graph.graph_summary import GraphSummary
from compiler.strategies import (
    ALLOWED_PASS_NAMES,
    ALLOWED_STRATEGIES,
    available_execution_providers,
    search_space,
)

_PROMPT_CFG = get_settings().prompts
MAX_HISTORY_ENTRIES = _PROMPT_CFG.max_history_entries
DEFAULT_PROMPT_MAX_CHARS = _PROMPT_CFG.max_chars
GENERIC_HARDWARE = "Generic CPU (unknown architecture/cores)"
PROMPT_VARIANTS: tuple[str, ...] = (
    "full",
    "no_rules",
    "basic_graph",
    "no_graph",
    "generic_hw",
    "no_hw_priors",
    "no_history",
)


class PromptBudgetError(ValueError):
    """Raised in strict mode when a prompt exceeds the configured character budget."""


def _build_system_prompt(variant: str = "full") -> str:
    header = (
        "You are a neural-compiler advisor for ONNX models targeting real-time UAV edge inference.\n\n"
        "You MUST choose only from the allowlisted strategy dimensions, graph passes, and available execution providers listed\n"
        "in the user prompt. Do NOT invent custom compiler flags, TensorRT tactics, or unavailable providers."
    )
    if variant == "no_hw_priors":
        header = (
            "You are a neural-compiler advisor for ONNX models targeting inference optimization.\n\n"
            "You MUST choose only from the allowlisted strategy dimensions, graph passes, and available execution providers listed\n"
            "in the user prompt. Do NOT invent custom compiler flags, TensorRT tactics, or unavailable providers."
        )
    rule_threads = (
        '1. Threading: On 4-8 shared CPU cores, intra_op_num_threads=4 (or 1-2 for tiny models <0.05 GFLOPs) with '
        'execution_mode="sequential" and inter_op_num_threads=1 avoids thread contention; only use '
        'intra_op_num_threads=8 on compute-heavy models (>2 GFLOPs) if 4 threads is slower.'
    )
    rule_graph = (
        'Graph optimization & passes: Start with "extended" or "all" for standard CNNs; if depthwise convolutions or '
        'attention (MatMul->Softmax) are present and latency is high, test "basic" or "disable" with '
        'passes=["onnx_shape_infer", "fuse_bn_into_conv"] to avoid layout-transpose overhead while keeping Conv+BN fused.'
    )
    rule_prec = (
        'Precision & quantization safety: Prefer "fp32" for fast models already well below deadline; test '
        '"int8_dynamic" on MatMul/Gemm/Conv-heavy models, and include "exclude_sensitive_quant_nodes" in passes when '
        'quantizing models with attention or Softmax/Sigmoid detection heads.'
    )
    rules: list[str] = []
    if variant != "no_rules":
        if variant == "no_hw_priors":
            rules = [
                f"1. {rule_graph}",
                f"2. {rule_prec}",
                "3. Closed-loop exploration: When historical benchmark feedback is provided, NEVER repeat a config that was already tested. Propose a distinct configuration that improves upon the [BEST] p95_ms.",
                '4. Keep "rationale" under 25 words so JSON output is never truncated.',
            ]
            rules_hdr = "General compiler decision rules (no hardware-specific threading priors):"
        else:
            rules = [
                rule_threads,
                f"2. {rule_graph}",
                f"3. {rule_prec}",
                "4. Closed-loop exploration: When historical benchmark feedback is provided, NEVER repeat a config that was already tested. Propose a distinct configuration that improves upon the [BEST] p95_ms.",
                '5. Keep "rationale" under 25 words so JSON output is never truncated.',
            ]
            rules_hdr = "Decision rules for ONNX Runtime on shared ARM64 CPU:"
    else:
        rules_hdr = ""
        rules = [
            "When historical benchmark feedback is provided, NEVER repeat a config that was already tested, and improve upon the [BEST] p95_ms.",
            'Keep "rationale" under 25 words so JSON output is never truncated.',
        ]

    schema_block = """Return ONLY valid JSON matching:
{
  "strategy": "baseline" | "ort_basic" | "ort_extended" | "ort_all",
  "passes": ["onnx_shape_infer" | "eliminate_nop_nodes" | "fuse_bn_into_conv" | "exclude_sensitive_quant_nodes"],
  "config": {
    "execution_provider": "<one of the available execution providers listed below>",
    "graph_optimization_level": "disable" | "basic" | "extended" | "all",
    "precision": "fp32" | "int8_dynamic" | "int8_static",
    "execution_mode": "sequential" | "parallel",
    "intra_op_num_threads": 1 | 2 | 4 | 8,
    "inter_op_num_threads": 1 | 2,
    "enable_mem_pattern": true | false
  },
  "rationale": "<concise technical justification under 25 words>",
  "source": "<advisor name>"
}"""
    parts = [header, ""]
    if rules_hdr:
        parts.append(rules_hdr)
    parts.extend(rules)
    parts.extend(["", schema_block])
    return "\n".join(parts)


def build_system_prompt(variant: str = "full") -> str:
    """Build system prompt tailored to the requested ablation variant."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; allowed={PROMPT_VARIANTS}")
    return _build_system_prompt(variant)


SYSTEM_PROMPT = _build_system_prompt("full")
SYSTEM_PROMPT_NO_HW_RULES = _build_system_prompt("no_hw_priors")
SYSTEM_PROMPT_NO_RULES = _build_system_prompt("no_rules")


def _jetson_model() -> str | None:
    for devtree in (Path("/proc/device-tree/model"), Path("/sys/firmware/devicetree/base/model")):
        try:
            if devtree.is_file():
                txt = devtree.read_text(encoding="utf-8", errors="ignore").strip("\x00 \n")
                if txt:
                    return txt
        except OSError:
            continue
    return None


def probe_hardware_summary() -> str:
    """Return a concise, deterministic runtime-probed hardware description without subprocess overhead."""
    sys_name = platform.system() or "Linux"
    machine = platform.machine() or "aarch64"
    cores = os.cpu_count() or 1
    eps = list(available_execution_providers())
    nvidia_present = False
    power_mode: str | None = None
    try:
        from nnc.backends.tensorrt import nvidia_probe
        from nnc.probe import jetson_power_mode

        nvidia_present, _ = nvidia_probe()
        power_mode = jetson_power_mode()
    except Exception:
        nvidia_present = False
    board = _jetson_model()
    extras = ""
    if board:
        extras += f", board={board}"
    if power_mode:
        extras += f", power_mode={power_mode}"
    gpu_note = "nvidia_gpu=present" if nvidia_present else "nvidia_gpu=absent"
    return (
        f"{sys_name} {machine} CPU (logical_cores={cores}, {gpu_note}{extras}, "
        f"installed_eps={eps}, shared with PX4/ROS 2 flight stack)"
    )


def allowlist_block(*, available_only: bool = True, include_int8_static: bool | None = True) -> str:
    """Render the allowlisted strategy dimensions from compiler.strategies.search_space."""
    space = search_space(available_only=available_only, include_int8_static=include_int8_static)
    lines = ["Allowlisted preset strategies:"]
    for name, strategy in ALLOWED_STRATEGIES.items():
        lines.append(f"- {name}: {strategy.description}")
    lines.extend(
        [
            "",
            "Allowlisted pre-coded graph passes (optional 'passes' list):",
            f"- passes: {list(ALLOWED_PASS_NAMES)}",
            "",
            "Allowlisted multi-dimensional configuration space:",
            f"- execution_provider (installed on this host): {space['execution_provider']}",
            f"- graph_optimization_level: {space['graph_optimization_level']}",
            f"- precision: {space['precision']} (prefer 'fp32' or 'int8_dynamic' unless static calibration is requested)",
            f"- execution_mode: {space['execution_mode']}",
            f"- intra_op_num_threads: {space['intra_op_num_threads']}",
            f"- inter_op_num_threads: {space['inter_op_num_threads']}",
            f"- enable_mem_pattern: {space['enable_mem_pattern']}",
        ]
    )
    return "\n".join(lines)


def _history_config_key(rec: dict[str, Any]) -> str:
    strat = rec.get("strategy")
    if not isinstance(strat, dict):
        return json.dumps(strat, sort_keys=True, separators=(",", ":"))
    cfg = strat.get("config")
    if isinstance(cfg, dict):
        return json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return str(strat.get("strategy") or "unknown")


def _history_status(item: dict[str, Any]) -> tuple[bool, bool, list[str]]:
    """Return (eligible_for_best, is_verified, violations) for a history record."""
    comp = item.get("compile") or {}
    constraints = item.get("constraints") if isinstance(item.get("constraints"), dict) else {}
    violations = list(constraints.get("violations") or [])
    enforced = bool(constraints.get("enforced"))

    if not comp.get("ok"):
        return False, enforced, violations or ["compile_failed"]
    if item.get("fidelity_error"):
        return False, enforced, violations or ["fidelity_failed"]
    if enforced:
        if item.get("constraint_ok") is False or constraints.get("ok") is False:
            return False, True, violations or ["constraint_violation"]
        if item.get("fidelity") is None:
            return False, True, violations or ["fidelity_unavailable"]
        return True, True, []
    return True, False, []


def _rank_latency(item: dict[str, Any]) -> float:
    eligible, _, _ = _history_status(item)
    if not eligible:
        return float("inf")
    lat = (item.get("benchmark") or {}).get("latency_ms") or {}
    val = lat.get("p95") if lat.get("p95") is not None else lat.get("mean")
    return float(val) if isinstance(val, (int, float)) and val > 0 else float("inf")


def _select_bounded_history(
    history_records: list[dict[str, Any]],
    *,
    model_sha256: str | None = None,
    limit: int = MAX_HISTORY_ENTRIES,
) -> tuple[list[dict[str, Any]], int]:
    """Filter by model_sha256 if present, deduplicate by config, and select up to 2 best + 2 most recent."""
    filtered: list[dict[str, Any]] = []
    for rec in history_records:
        if not isinstance(rec, dict):
            continue
        rec_sha = (rec.get("model") or {}).get("sha256") if isinstance(rec.get("model"), dict) else None
        if model_sha256 and rec_sha and rec_sha != model_sha256:
            continue
        filtered.append(rec)

    if not filtered or limit <= 0:
        return [], 0

    dedup_by_key: dict[str, tuple[int, dict[str, Any]]] = {}
    for idx, rec in enumerate(filtered):
        key = _history_config_key(rec)
        dedup_by_key[key] = (idx, rec)

    unique_ordered = [pair[1] for pair in sorted(dedup_by_key.values(), key=lambda item: item[0])]
    total_unique = len(unique_ordered)
    if total_unique <= limit:
        return unique_ordered, 0

    best_quota = max(1, limit // 2)
    recent_quota = max(1, limit - best_quota)

    recent_slice = unique_ordered[-recent_quota:]
    recent_keys = {_history_config_key(r) for r in recent_slice}

    valid_candidates = [
        r
        for r in unique_ordered
        if _history_config_key(r) not in recent_keys and _rank_latency(r) < float("inf")
    ]
    valid_candidates.sort(key=_rank_latency)
    best_slice = valid_candidates[:best_quota]

    selected_keys = {_history_config_key(r) for r in best_slice} | recent_keys
    if len(selected_keys) < limit:
        for r in reversed(unique_ordered):
            k = _history_config_key(r)
            if k not in selected_keys:
                best_slice.append(r)
                selected_keys.add(k)
                if len(selected_keys) >= limit:
                    break

    selected = [r for r in unique_ordered if _history_config_key(r) in selected_keys][:limit]
    omitted = max(0, total_unique - len(selected))
    return selected, omitted


def _fmt_num(val: Any, decimals: int = 2) -> str:
    if isinstance(val, float):
        return f"{round(val, decimals)}"
    return str(val)


def _telemetry_note(rec: dict[str, Any]) -> str:
    """Format compact hardware-telemetry feedback from telemetry summary if present."""
    tel = rec.get("telemetry")
    if not isinstance(tel, dict):
        return ""
    summ = tel.get("summary") if isinstance(tel.get("summary"), dict) else tel
    parts: list[str] = []
    for key, label in (
        ("max_temp_c", "max_temp_c"),
        ("mean_power_w", "power_w"),
        ("peak_ram_mb", "ram_mb"),
        ("gpu_util_pct", "gpu_pct"),
    ):
        val = summ.get(key)
        if isinstance(val, (int, float)):
            parts.append(f"{label}={round(float(val), 1)}")
    if summ.get("throttled") is True:
        parts.append("THROTTLED")
    return (" hw[" + ",".join(parts) + "]") if parts else ""


def format_history_feedback(
    history_records: list[dict[str, Any]] | None,
    *,
    limit: int = MAX_HISTORY_ENTRIES,
    model_sha256: str | None = None,
) -> str:
    if not history_records:
        return "No prior benchmark runs recorded for this model/host."
    selected, omitted = _select_bounded_history(
        history_records,
        model_sha256=model_sha256,
        limit=limit,
    )
    if not selected:
        return "No prior benchmark runs recorded for this model/host."

    best_key: str | None = None
    best_lat = float("inf")
    verified_exists = any(_history_status(rec)[0] and _history_status(rec)[1] for rec in selected)
    for rec in selected:
        eligible, verified, _ = _history_status(rec)
        if not eligible:
            continue
        if verified_exists and not verified:
            continue
        rlat = _rank_latency(rec)
        if rlat < best_lat:
            best_lat = rlat
            best_key = _history_config_key(rec)

    lines = [
        "Recent historical benchmark feedback (closed-loop context — DO NOT repeat any config below):"
    ]
    for rec in selected:
        strat = rec.get("strategy") or {}
        comp = rec.get("compile") or {}
        bench = rec.get("benchmark") or {}
        lat = bench.get("latency_ms") or {}
        fid = rec.get("fidelity") or {}
        cfg = strat.get("config")
        cfg_str = json.dumps(cfg, separators=(",", ":"), sort_keys=True) if isinstance(cfg, dict) else str(cfg)
        eligible, verified, violations = _history_status(rec)
        if not eligible:
            tag = f" [VIOLATION: {','.join(violations)}]"
        elif best_key is not None and _history_config_key(rec) == best_key:
            tag = " [BEST]"
        elif not verified:
            tag = " [UNVERIFIED]"
        else:
            tag = ""
        cos_val = fid.get("min_output_cosine_similarity", fid.get("min_cosine_similarity", fid.get("cosine_similarity")))
        lines.append(
            f"- strategy={strat.get('strategy')} config={cfg_str} "
            f"compile_ok={comp.get('ok')} mean_ms={_fmt_num(lat.get('mean'), 2)} "
            f"p95_ms={_fmt_num(lat.get('p95'), 2)} "
            f"cos_sim={_fmt_num(cos_val, 4)}{_telemetry_note(rec)}{tag}"
        )
    if omitted > 0:
        lines.append(f"({omitted} additional unique historical configuration(s) omitted by history budget)")
    return "\n".join(lines)


def _graph_block(summary: GraphSummary, variant: str, max_notes: int) -> str:
    if variant == "no_graph":
        return "Graph context: (not provided)"
    if variant == "basic_graph":
        basic = {
            "source": summary.source,
            "node_count": summary.node_count,
            "op_counts": summary.op_counts,
            "param_count": summary.param_count,
            "estimated_flops": summary.estimated_flops,
        }
        return "Graph summary JSON:\n" + json.dumps(basic, separators=(",", ":"), sort_keys=True)
    graph_dict = summary.prompt_dict(max_notes=max_notes)
    if max_notes <= 0:
        graph_dict.pop("notes", None)
        graph_dict.pop("_omitted_notes", None)
    return "Graph context JSON:\n" + json.dumps(graph_dict, separators=(",", ":"), sort_keys=True)


def build_prompt_report(
    summary: GraphSummary,
    *,
    hardware: str | None = None,
    objective: str | None = None,
    history_feedback: list[dict[str, Any]] | None = None,
    max_chars: int = DEFAULT_PROMPT_MAX_CHARS,
    variant: str = "full",
    include_int8_static: bool | None = True,
    strict: bool = False,
    strict_budget: bool | None = None,
) -> dict[str, Any]:
    """Build user prompt and return explicit character-budget accounting (not token count)."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; allowed={PROMPT_VARIANTS}")
    use_strict = strict if strict_budget is None else strict_budget
    prompt_cfg = get_settings().prompts
    resolved_objective = objective if objective is not None else prompt_cfg.objective
    if variant in {"generic_hw", "no_hw_priors"}:
        hw_text = GENERIC_HARDWARE
    else:
        hw_text = hardware if hardware is not None else probe_hardware_summary()
    hist = None if variant == "no_history" else history_feedback
    allow = allowlist_block(include_int8_static=include_int8_static)

    def _render(hist_limit: int, max_notes: int) -> str:
        history_block = format_history_feedback(
            hist,
            limit=hist_limit,
            model_sha256=summary.sha256,
        )
        return (
            f"{allow}\n\n"
            f"Target Hardware: {hw_text}\n"
            f"Objective: {resolved_objective}\n\n"
            f"{_graph_block(summary, variant, max_notes)}\n\n"
            f"{history_block}\n\n"
            "Respond with a single JSON object conforming strictly to the schema."
        )

    max_notes = prompt_cfg.max_notes
    prompt = _render(MAX_HISTORY_ENTRIES, max_notes)
    if max_chars > 0 and len(prompt) > max_chars and hist:
        prompt = _render(min(2, MAX_HISTORY_ENTRIES), max_notes)
    if max_chars > 0 and len(prompt) > max_chars and summary.notes:
        prompt = _render(min(2, MAX_HISTORY_ENTRIES) if hist else MAX_HISTORY_ENTRIES, 0)
    if max_chars > 0 and len(prompt) > max_chars and hist:
        for fallback_hist in (1, 0):
            prompt = _render(fallback_hist, 0)
            if len(prompt) <= max_chars:
                break

    char_count = len(prompt)
    budget_satisfied = True if max_chars <= 0 else (char_count <= max_chars)
    overflow_chars = 0 if budget_satisfied else (char_count - max_chars)
    if use_strict and not budget_satisfied:
        raise PromptBudgetError(
            f"Prompt char_count={char_count} exceeds max_chars={max_chars} even after truncating notes and history"
        )
    return {
        "prompt": prompt,
        "char_count": char_count,
        "max_chars": max_chars,
        "budget_satisfied": budget_satisfied,
        "overflow_chars": overflow_chars,
        "variant": variant,
    }


def user_prompt(
    summary: GraphSummary,
    *,
    hardware: str | None = None,
    objective: str | None = None,
    history_feedback: list[dict[str, Any]] | None = None,
    max_chars: int = DEFAULT_PROMPT_MAX_CHARS,
    variant: str = "full",
    include_int8_static: bool | None = True,
    strict: bool = False,
) -> str:
    """Render a compact user prompt subject to character budget accounting."""
    return str(
        build_prompt_report(
            summary,
            hardware=hardware,
            objective=objective,
            history_feedback=history_feedback,
            max_chars=max_chars,
            variant=variant,
            include_int8_static=include_int8_static,
            strict=strict,
        )["prompt"]
    )
