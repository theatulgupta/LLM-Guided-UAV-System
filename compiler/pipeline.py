"""Compile + benchmark an ONNX model through an allowlisted strategy and backend."""

from __future__ import annotations

import math
import resource
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx

from compiler.evaluation.fidelity import compare_outputs_multi
from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.history import append_history, new_run_record, write_run_json
from compiler.llm.recommendation_engine import load_recent_history, recommend_strategy
from compiler.optimization.passes import apply_strategy
from compiler.optimization.quantizer import quantize_model_bytes
from compiler.strategies import Strategy
from compiler.utils import utc_now_iso
from nnc.backends.base import Backend, BackendSkip, CompiledModel
from nnc.backends.ort_cpu import OrtCpuBackend
from nnc.backends.tensorrt import TensorRtBackend
from nnc.probe import probe_host

BackendName = Literal["ort_cpu", "tensorrt"]


def get_backend(name: BackendName) -> Backend:
    if name == "ort_cpu":
        return OrtCpuBackend()
    if name == "tensorrt":
        return TensorRtBackend()
    raise ValueError(f"unknown backend {name!r}")


def _read_rss_mb() -> float | None:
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


def _peak_rss_mb() -> float | None:
    try:
        val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
        return val if val > 0 else None
    except Exception:
        return None


def _input_feeds(compiled: CompiledModel, model: onnx.ModelProto, rng: np.random.Generator) -> dict[str, np.ndarray]:
    inits = {item.name for item in model.graph.initializer}
    feeds: dict[str, np.ndarray] = {}
    session_inputs = compiled.session.get_inputs()
    for item in session_inputs:
        if item.name in inits:
            continue
        shape = []
        for dim in item.shape:
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            else:
                shape.append(1)
        dtype = np.float32 if item.type == "tensor(float)" else np.float32
        feeds[item.name] = rng.standard_normal(shape, dtype=dtype)
    return feeds


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    if not ordered:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}

    def pct(p: float) -> float:
        idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
        return float(ordered[idx])

    mean = float(sum(ordered) / len(ordered))
    return {
        "mean": mean,
        "p50": pct(50),
        "p95": pct(95),
        "p99": pct(99),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    }


def _compile_with_strategy(backend: Backend, model_bytes: bytes, strategy: Strategy) -> CompiledModel:
    if isinstance(backend, OrtCpuBackend):
        return backend.compile(
            model_bytes,
            graph_opt=strategy.ort_graph_opt,
            execution_provider=strategy.execution_provider,
            execution_mode=strategy.execution_mode,
            intra_op_num_threads=strategy.intra_op_num_threads,
            inter_op_num_threads=strategy.inter_op_num_threads,
            enable_mem_pattern=strategy.enable_mem_pattern,
        )
    return backend.compile(model_bytes, graph_opt=strategy.ort_graph_opt)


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
            cos_val = fidelity.get("min_cosine_similarity")
            if cos_val is None:
                cos_val = fidelity.get("cosine_similarity")
            if not isinstance(cos_val, (int, float)) or not math.isfinite(float(cos_val)):
                violations.append("fidelity_unavailable")
            elif float(cos_val) < min_cosine:
                violations.append("min_cosine_similarity_not_met")

    return {
        "enforced": True,
        "ok": len(violations) == 0,
        "min_cosine": min_cosine,
        "max_latency_ms": max_latency_ms,
        "violations": violations,
    }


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
    min_cosine: float = 0.99,
    max_latency_ms: float | None = None,
    enforce_constraints: bool = False,
    warmup: int = 10,
    iters: int = 50,
    seed: int = 0,
    results_dir: Path | None = None,
    model_kind: str = "onnx",
) -> dict[str, Any]:
    rss_before = _read_rss_mb()
    try:
        loaded = load_graph(model_path, check=True)
    except Exception as exc:  # noqa: BLE001 — invalid graphs are compile failures
        loaded = load_graph(model_path, check=False)
        summary = summarize_graph(loaded)
        constraints = evaluate_constraints(
            compile_ok=False,
            p95_latency_ms=None,
            fidelity=None,
            fidelity_checked=check_fidelity,
            min_cosine=min_cosine,
            max_latency_ms=max_latency_ms,
            enforce_constraints=enforce_constraints,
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
        _persist(record, results_dir)
        return record

    summary = summarize_graph(loaded)
    history_feedback = load_recent_history(results_dir, model_sha256=loaded.sha256)
    t_rec0 = time.perf_counter()
    recommendation = recommend_strategy(
        summary,
        client=client,
        override=strategy_name,
        override_strategy=strategy_obj,
        history_feedback=history_feedback,
        fallback_on_error=fallback_on_error,
    )
    recommend_ms = (time.perf_counter() - t_rec0) * 1000.0
    strategy = recommendation.strategy

    run_id = str(uuid.uuid4())
    host = probe_host()
    backend = get_backend(backend_name)
    available, skip_reason = backend.available()
    model_size_mb = round(len(loaded.bytes) / (1024.0 * 1024.0), 4)

    record: dict[str, Any] = new_run_record(
        run_id=run_id,
        model={
            "path": str(model_path),
            "sha256": loaded.sha256,
            "kind": model_kind,
            "opset": loaded.opset,
            "model_size_mb": model_size_mb,
        },
        graph=summary.to_dict(),
        backend=backend_name,
        strategy=recommendation.to_dict(),
        host={
            "machine": host["platform"]["machine"],
            "python": host["platform"]["python"],
            "nvidia": host["nvidia"],
        },
        timing={"recommend_ms": recommend_ms},
    )

    if not available:
        skip = BackendSkip(backend=backend_name, reason=skip_reason or "unavailable")
        constraints = evaluate_constraints(
            compile_ok=False,
            p95_latency_ms=None,
            fidelity=None,
            fidelity_checked=check_fidelity,
            min_cosine=min_cosine,
            max_latency_ms=max_latency_ms,
            enforce_constraints=enforce_constraints,
        )
        record["compile"] = {"ok": False, "ms": None, "error": None}
        record["benchmark"] = None
        record["constraints"] = constraints
        record["constraint_ok"] = constraints["ok"]
        record["skip"] = skip.to_dict()
        _persist(record, results_dir)
        return record

    compile_error: str | None = None
    compiled: CompiledModel | None = None
    optimized = loaded.model
    prepared_bytes = loaded.bytes
    t0 = time.perf_counter()
    try:
        optimized = apply_strategy(loaded.model, strategy, verify_contracts=True)
        optimized_bytes = optimized.SerializeToString()
        prepared_bytes = quantize_model_bytes(
            optimized_bytes,
            strategy.precision,
            exclude_sensitive_nodes=("exclude_sensitive_quant_nodes" in strategy.passes),
        )
        compiled = _compile_with_strategy(backend, prepared_bytes, strategy)
        trial_rng = np.random.default_rng(seed)
        trial_feeds = _input_feeds(compiled, optimized, trial_rng)
        backend.infer(compiled, trial_feeds)
    except Exception as exc:  # noqa: BLE001 — persist the failure, do not fake success
        compile_error = f"{type(exc).__name__}: {exc}"
        compiled = None
    compile_ms = (time.perf_counter() - t0) * 1000.0
    compiled_size_mb = round(len(prepared_bytes) / (1024.0 * 1024.0), 4)

    if compiled is None:
        constraints = evaluate_constraints(
            compile_ok=False,
            p95_latency_ms=None,
            fidelity=None,
            fidelity_checked=check_fidelity,
            min_cosine=min_cosine,
            max_latency_ms=max_latency_ms,
            enforce_constraints=enforce_constraints,
        )
        record["compile"] = {"ok": False, "ms": compile_ms, "error": compile_error}
        record["benchmark"] = None
        record["constraints"] = constraints
        record["constraint_ok"] = constraints["ok"]
        record["skip"] = None
        _persist(record, results_dir)
        return record

    fidelity: dict[str, Any] | None = None
    fidelity_error: str | None = None
    if check_fidelity and isinstance(backend, OrtCpuBackend):
        try:
            ref = backend.compile(loaded.model.SerializeToString(), graph_opt="disable")
            if fidelity_feeds is not None:
                feeds_list = fidelity_feeds
                input_source = fidelity_source or "representative"
            else:
                fid_rng = np.random.default_rng(seed)
                n_samples = max(1, int(fidelity_samples))
                feeds_list = [_input_feeds(compiled, optimized, fid_rng) for _ in range(n_samples)]
                input_source = fidelity_source or "synthetic"
            ref_outs_list = [backend.infer(ref, f) for f in feeds_list]
            cand_outs_list = [backend.infer(compiled, f) for f in feeds_list]
            fidelity = compare_outputs_multi(ref_outs_list, cand_outs_list)
            fidelity["input_source"] = input_source
            fidelity["seed"] = seed
        except Exception as exc:  # noqa: BLE001
            fidelity = None
            fidelity_error = f"{type(exc).__name__}: {exc}"

    rng = np.random.default_rng(seed)
    feeds = _input_feeds(compiled, optimized, rng)
    warmup_iters = max(0, int(warmup))
    measured_iters = max(1, int(iters))
    for _ in range(warmup_iters):
        backend.infer(compiled, feeds)

    samples: list[float] = []
    for _ in range(measured_iters):
        t1 = time.perf_counter()
        backend.infer(compiled, feeds)
        samples.append((time.perf_counter() - t1) * 1000.0)

    rss_after = _read_rss_mb()
    latency = _latency_stats(samples)
    mean = latency["mean"]
    throughput = 1000.0 / mean if mean > 0 else 0.0
    record["compile"] = {
        "ok": True,
        "ms": compile_ms,
        "error": None,
        "providers": list(compiled.providers),
        "graph_opt": strategy.ort_graph_opt,
        "precision": strategy.precision,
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
        "throughput_ips": throughput,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "peak_rss_mb": _peak_rss_mb(),
        "measured_at": utc_now_iso(),
    }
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

    constraints = evaluate_constraints(
        compile_ok=True,
        p95_latency_ms=latency["p95"],
        fidelity=fidelity,
        fidelity_checked=check_fidelity,
        min_cosine=min_cosine,
        max_latency_ms=max_latency_ms,
        enforce_constraints=enforce_constraints,
    )
    record["constraints"] = constraints
    record["constraint_ok"] = constraints["ok"]
    record["skip"] = None
    _persist(record, results_dir)
    return record


def _persist(record: dict[str, Any], results_dir: Path | None) -> None:
    if results_dir is None:
        return
    run_path = results_dir / "runs" / f"{record['run_id']}.json"
    write_run_json(run_path, record)
    append_history(results_dir / "history.jsonl", record)


def analyze_only(model_path: Path) -> tuple[Any, Any]:
    loaded = load_graph(model_path)
    return loaded, summarize_graph(loaded)
