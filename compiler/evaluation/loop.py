"""Repeated configuration measurement and bounded, deduplicated closed-loop optimization."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np

from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.llm.recommendation_engine import recommend_strategy
from compiler.pipeline import DEFAULT_PIPELINE, CompilerPipeline, evaluate_constraints
from compiler.strategies import Strategy


def iqr(vals: Sequence[float]) -> float:
    """Return interquartile range using linear percentile interpolation."""
    if len(vals) < 2:
        return 0.0
    return float(np.percentile(vals, 75, method="linear") - np.percentile(vals, 25, method="linear"))


def measure_config(
    model_path: Path,
    strategy: Strategy,
    *,
    pipeline: CompilerPipeline | None = None,
    repeats: int = 1,
    warmup: int = 10,
    iters: int = 50,
    metric: str = "p95",
    check_fidelity: bool = True,
    fidelity_samples: int = 20,
    fidelity_feeds: list[dict[str, np.ndarray]] | None = None,
    fidelity_source: str | None = None,
    min_cosine: float = 0.99,
    max_latency_ms: float | None = None,
    seed: int = 0,
    input_shapes: dict[str, list[int]] | None = None,
    calibration_images: list[Path | str] | None = None,
    telemetry: str = "auto",
    sustained_s: float = 0.0,
    cpu_affinity: Sequence[int] | None = None,
    measure_memory: bool = False,
) -> dict[str, Any]:
    """Build and time a Strategy `repeats` times, gating acceptance on median P95 and fidelity."""
    active_pipeline = pipeline or DEFAULT_PIPELINE
    t0 = time.perf_counter()
    reps: list[dict[str, Any]] = []
    for rep in range(max(1, int(repeats))):
        rec = active_pipeline.run(
            model_path,
            strategy_obj=strategy,
            check_fidelity=check_fidelity and rep == 0,
            fidelity_samples=fidelity_samples,
            fidelity_feeds=fidelity_feeds,
            fidelity_source=fidelity_source,
            min_cosine=min_cosine,
            max_latency_ms=None,
            enforce_constraints=False,
            warmup=warmup,
            iters=iters,
            seed=seed,
            results_dir=None,
            input_shapes=input_shapes,
            calibration_images=calibration_images,
            telemetry=telemetry,
            sustained_s=sustained_s,
            cpu_affinity=cpu_affinity,
            measure_memory=measure_memory and rep == 0,
            history_feedback=[],
        )
        reps.append(rec)
        if not rec["compile"]["ok"]:
            break

    first = reps[0]
    ok = all(r["compile"]["ok"] for r in reps)
    vals = {
        m: [float(r["benchmark"]["latency_ms"][m]) for r in reps if r["compile"]["ok"]]
        for m in ("mean", "p50", "p95", "p99")
    }
    med = {m: (statistics.median(v) if v else None) for m, v in vals.items()}
    fidelity = first.get("fidelity")
    constraints = evaluate_constraints(
        compile_ok=ok,
        p95_latency_ms=med["p95"],
        fidelity=fidelity,
        fidelity_checked=check_fidelity,
        min_cosine=min_cosine,
        max_latency_ms=max_latency_ms,
        enforce_constraints=True,
    )
    tel = [((r.get("telemetry") or {}).get("summary") or {}) for r in reps]
    mean_med = med.get("mean")
    simulated_eval_s = (
        ((max(0, warmup) + max(1, iters)) * float(mean_med) * len(reps)) / 1000.0
        if isinstance(mean_med, (int, float)) and math.isfinite(float(mean_med))
        else 0.0
    )
    return {
        "config": strategy.config_dict(),
        "passes": list(strategy.passes),
        "strategy": strategy.name,
        "compile_ok": ok,
        "compile_error": first["compile"].get("error"),
        "compile_ms": first["compile"].get("ms"),
        "providers": first["compile"].get("providers"),
        "precision_effective": first["compile"].get("precision_effective"),
        "quantization": first["compile"].get("quantization"),
        "repeats": len(reps),
        "latency_ms": med,
        "mean_ms": med.get("mean"),
        "latency_samples_ms": vals,
        "metric": metric,
        "value_ms": med.get(metric),
        "iqr_ms": iqr(vals[metric]) if vals.get(metric) else None,
        "fidelity": fidelity,
        "fidelity_error": first.get("fidelity_error"),
        "constraints": constraints,
        "constraint_ok": constraints["ok"],
        "telemetry": tel[0] if tel else None,
        "telemetry_reps": tel,
        "host_load": [r.get("host_load") for r in reps],
        "peak_rss_mb": (first.get("benchmark") or {}).get("peak_rss_mb"),
        "measure_s": time.perf_counter() - t0,
        "simulated_eval_s": simulated_eval_s,
    }


def history_item(sha256: str, recommendation_dict: dict[str, Any], meas: dict[str, Any]) -> dict[str, Any]:
    """Convert a repeated measurement entry into a pipeline-shaped history record."""
    return {
        "model": {"sha256": sha256},
        "strategy": recommendation_dict,
        "compile": {"ok": meas["compile_ok"]},
        "benchmark": {
            "latency_ms": {
                "mean": meas["latency_ms"].get("mean"),
                "p95": meas["latency_ms"].get("p95"),
            }
        },
        "fidelity": meas.get("fidelity"),
        "fidelity_error": meas.get("fidelity_error"),
        "constraints": meas.get("constraints"),
        "constraint_ok": meas.get("constraint_ok"),
        "telemetry": {"summary": meas.get("telemetry") or {}},
    }


def best_of(measurements: Sequence[dict[str, Any]], *, eligible_only: bool = True) -> dict[str, Any] | None:
    """Return minimum-latency measurement matching compile and optional constraint gates."""
    pool = [
        m
        for m in measurements
        if m.get("compile_ok")
        and isinstance(m.get("value_ms"), (int, float))
        and math.isfinite(float(m["value_ms"]))
        and (not eligible_only or m.get("constraint_ok") is True)
    ]
    return min(pool, key=lambda m: float(m["value_ms"])) if pool else None


def best_so_far(measurements: Sequence[dict[str, Any]]) -> list[float | None]:
    """Compute cumulative best valid latency curve across sequential evaluations."""
    out: list[float | None] = []
    cur: float | None = None
    for m in measurements:
        if m.get("compile_ok") and m.get("constraint_ok") is True and m.get("value_ms") is not None:
            v = float(m["value_ms"])
            cur = v if cur is None else min(cur, v)
        out.append(cur)
    return out


def run_llm_loop(
    model_path: Path,
    client: Any,
    *,
    pipeline: CompilerPipeline | None = None,
    rounds: int = 3,
    use_history: bool = True,
    dedup: bool = True,
    stop_on_duplicate: bool = False,
    measure_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute bounded propose -> gate -> measure -> feedback loop with hard de-duplication."""
    mk = dict(measure_kwargs or {})
    if pipeline is not None and "pipeline" not in mk:
        mk["pipeline"] = pipeline
    summary = summarize_graph(load_graph(model_path, check=False))
    history: list[dict[str, Any]] = []
    measured_configs: list[dict[str, Any]] = []
    rounds_out: list[dict[str, Any]] = []
    t_loop = time.perf_counter()
    llm_ms_total = 0.0

    for rnd in range(1, int(rounds) + 1):
        t_rec = time.perf_counter()
        rec = recommend_strategy(
            summary,
            client=client,
            history_feedback=(history if use_history else None),
            exclude_configs=measured_configs,
            fallback_on_error=True,
            dedup=dedup,
            max_dedup_retries=1,
        )
        rec_ms = (time.perf_counter() - t_rec) * 1000.0
        llm_ms_total += rec_ms
        rec_dict = rec.to_dict()
        duplicate = rec.rejection_kind == "duplicate"
        cfg_json = json.dumps(rec.strategy.config_dict(), sort_keys=True)
        already_seen = any(json.dumps(c, sort_keys=True) == cfg_json for c in measured_configs)

        if rec.fallback_triggered and already_seen:
            meas = next(
                (
                    x["measurement"]
                    for x in rounds_out
                    if x["measurement"] and x["measurement"]["config"] == rec.strategy.config_dict()
                ),
                None,
            )
            reused = True
        else:
            meas = measure_config(model_path, rec.strategy, **mk)
            reused = False

        if meas is not None and not reused:
            measured_configs.append(rec.strategy.config_dict())
            history.append(history_item(summary.sha256, rec_dict, meas))

        rounds_out.append(
            {
                "round": rnd,
                "recommendation": rec_dict,
                "recommend_ms": rec_ms,
                "fallback_triggered": rec.fallback_triggered,
                "rejection_kind": rec.rejection_kind,
                "rejection_reason": rec.rejection_reason,
                "duplicate": duplicate,
                "measurement_reused": reused,
                "measurement": meas,
            }
        )
        if duplicate and stop_on_duplicate:
            break

    meas_list = [x["measurement"] for x in rounds_out if x["measurement"] is not None and not x["measurement_reused"]]
    best = best_of(meas_list, eligible_only=True)
    best_compiled = best_of(meas_list, eligible_only=False)
    kinds: dict[str, int] = {}
    for x in rounds_out:
        if x["rejection_kind"]:
            kinds[x["rejection_kind"]] = kinds.get(x["rejection_kind"], 0) + 1
    return {
        "rounds_requested": int(rounds),
        "rounds": rounds_out,
        "best": best,
        "best_compiled": best_compiled,
        "best_so_far_ms": best_so_far(meas_list),
        "unique_configs_measured": len(measured_configs),
        "llm_calls": sum(int(x["recommendation"].get("llm_calls", 1)) for x in rounds_out),
        "gate_rejections": kinds,
        "valid_rate": sum(1 for x in rounds_out if not x["fallback_triggered"]) / max(1, len(rounds_out)),
        "llm_time_s": llm_ms_total / 1000.0,
        "measure_time_s": sum(m.get("measure_s", 0.0) for m in meas_list),
        "wall_time_s": time.perf_counter() - t_loop,
        "use_history": use_history,
        "client": getattr(client, "name", type(client).__name__),
        "prompt_variant": getattr(client, "prompt_variant", None),
        "model_sha256": summary.sha256,
    }
