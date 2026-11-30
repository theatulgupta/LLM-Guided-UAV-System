"""Prompts that constrain an LLM to the multi-dimensional strategy allowlist."""

from __future__ import annotations

import json
import os
import platform
from typing import Any

from compiler.graph.graph_summary import GraphSummary
from compiler.strategies import (
    ALLOWED_ENABLE_MEM_PATTERN,
    ALLOWED_EXECUTION_MODES,
    ALLOWED_GRAPH_OPT_LEVELS,
    ALLOWED_INTER_OP_THREADS,
    ALLOWED_INTRA_OP_THREADS,
    ALLOWED_PASS_NAMES,
    ALLOWED_PRECISIONS,
    ALLOWED_STRATEGIES,
    available_execution_providers,
)

MAX_HISTORY_ENTRIES = 4
DEFAULT_PROMPT_MAX_CHARS = 3200

SYSTEM_PROMPT = """You are a neural-compiler advisor for ONNX models targeting real-time UAV edge inference.

You MUST choose only from the allowlisted strategy dimensions, graph passes, and available execution providers listed
in the user prompt. Do NOT invent custom compiler flags, TensorRT tactics, or unavailable providers.

Decision rules for ONNX Runtime on shared ARM64 CPU:
1. Threading: On 4-8 shared CPU cores, intra_op_num_threads=4 (or 1-2 for tiny models <0.05 GFLOPs) with execution_mode="sequential" and inter_op_num_threads=1 avoids thread contention; only use intra_op_num_threads=8 on compute-heavy models (>2 GFLOPs) if 4 threads is slower.
2. Graph optimization & passes: Start with "extended" or "all" for standard CNNs; if depthwise convolutions or attention (MatMul->Softmax) are present and latency is high, test "basic" or "disable" with passes=["onnx_shape_infer", "fuse_bn_into_conv"] to avoid layout-transpose overhead while keeping Conv+BN fused.
3. Precision & quantization safety: Prefer "fp32" for fast models already well below deadline; test "int8_dynamic" on MatMul/Gemm/Conv-heavy models, and include "exclude_sensitive_quant_nodes" in passes when quantizing models with attention or Softmax/Sigmoid detection heads.
4. Closed-loop exploration: When historical benchmark feedback is provided, NEVER repeat a config that was already tested. Propose a distinct configuration that improves upon the [BEST] p95_ms.
5. Keep "rationale" under 25 words so JSON output is never truncated.

Return ONLY valid JSON matching:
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
}
"""


def probe_hardware_summary() -> str:
    """Return a concise, deterministic runtime-probed hardware description without subprocess overhead."""
    sys_name = platform.system() or "Linux"
    machine = platform.machine() or "aarch64"
    cores = os.cpu_count() or 1
    eps = list(available_execution_providers())
    nvidia_present = False
    try:
        from nnc.backends.tensorrt import nvidia_probe

        nvidia_present, _ = nvidia_probe()
    except Exception:
        nvidia_present = False
    gpu_note = "nvidia_gpu=present" if nvidia_present else "nvidia_gpu=absent"
    return (
        f"{sys_name} {machine} CPU (logical_cores={cores}, {gpu_note}, "
        f"installed_eps={eps}, shared with PX4/ROS 2 flight stack)"
    )


def allowlist_block() -> str:
    avail_eps = list(available_execution_providers())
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
            f"- execution_provider (installed on this host): {avail_eps}",
            f"- graph_optimization_level: {list(ALLOWED_GRAPH_OPT_LEVELS)}",
            f"- precision: {list(ALLOWED_PRECISIONS[:3])} (prefer 'fp32' or 'int8_dynamic' unless static calibration is requested)",
            f"- execution_mode: {list(ALLOWED_EXECUTION_MODES)}",
            f"- intra_op_num_threads: {list(ALLOWED_INTRA_OP_THREADS)}",
            f"- inter_op_num_threads: {list(ALLOWED_INTER_OP_THREADS)}",
            f"- enable_mem_pattern: {list(ALLOWED_ENABLE_MEM_PATTERN)}",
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
        lines.append(
            f"- strategy={strat.get('strategy')} config={cfg_str} "
            f"compile_ok={comp.get('ok')} mean_ms={_fmt_num(lat.get('mean'), 2)} "
            f"p95_ms={_fmt_num(lat.get('p95'), 2)} "
            f"cos_sim={_fmt_num(fid.get('cosine_similarity'), 4)}{tag}"
        )
    if omitted > 0:
        lines.append(f"({omitted} additional unique historical configuration(s) omitted by history budget)")
    return "\n".join(lines)


def build_prompt_report(
    summary: GraphSummary,
    *,
    hardware: str | None = None,
    objective: str = "Minimize P95 inference latency under 80 ms while preserving accuracy (cosine_similarity >= 0.99)",
    history_feedback: list[dict[str, Any]] | None = None,
    max_chars: int = DEFAULT_PROMPT_MAX_CHARS,
) -> dict[str, Any]:
    """Build user prompt and return explicit character-budget accounting (not token count)."""
    hw_text = hardware if hardware is not None else probe_hardware_summary()

    def _render(hist_limit: int, max_notes: int) -> str:
        graph_dict = summary.prompt_dict(max_notes=max_notes)
        if max_notes <= 0:
            graph_dict.pop("notes", None)
            graph_dict.pop("_omitted_notes", None)
        graph_json = json.dumps(graph_dict, separators=(",", ":"), sort_keys=True)
        history_block = format_history_feedback(
            history_feedback,
            limit=hist_limit,
            model_sha256=summary.sha256,
        )
        return (
            f"{allowlist_block()}\n\n"
            f"Target Hardware: {hw_text}\n"
            f"Objective: {objective}\n\n"
            f"Graph context JSON:\n{graph_json}\n\n"
            f"{history_block}\n\n"
            "Respond with a single JSON object conforming strictly to the schema."
        )

    prompt = _render(MAX_HISTORY_ENTRIES, 4)
    if max_chars > 0 and len(prompt) > max_chars and history_feedback:
        prompt = _render(2, 4)
    if max_chars > 0 and len(prompt) > max_chars and summary.notes:
        prompt = _render(2 if history_feedback else MAX_HISTORY_ENTRIES, 0)

    char_count = len(prompt)
    budget_satisfied = True if max_chars <= 0 else (char_count <= max_chars)
    overflow_chars = 0 if budget_satisfied else (char_count - max_chars)
    return {
        "prompt": prompt,
        "char_count": char_count,
        "max_chars": max_chars,
        "budget_satisfied": budget_satisfied,
        "overflow_chars": overflow_chars,
    }


def user_prompt(
    summary: GraphSummary,
    *,
    hardware: str | None = None,
    objective: str = "Minimize P95 inference latency under 80 ms while preserving accuracy (cosine_similarity >= 0.99)",
    history_feedback: list[dict[str, Any]] | None = None,
    max_chars: int = DEFAULT_PROMPT_MAX_CHARS,
) -> str:
    return str(
        build_prompt_report(
            summary,
            hardware=hardware,
            objective=objective,
            history_feedback=history_feedback,
            max_chars=max_chars,
        )["prompt"]
    )
