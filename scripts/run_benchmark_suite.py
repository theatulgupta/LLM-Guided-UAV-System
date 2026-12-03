#!/usr/bin/env python3
"""Controlled benchmark, ablation, and quantization runner."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any
import urllib.request

import numpy as np
import onnx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from compiler.evaluation.accuracy import evaluate_yolo_map
from compiler.evaluation.fidelity import compare_outputs_multi
from compiler.evaluation.image_calibration import letterbox_pil
from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.llm.llm_client import (
    HeuristicLlmClient,
    HostedStructuredLlmClient,
    PromptRulesClient,
    _extract_json_object,
    _openai_compatible_chat,
    proposal_from_dict,
    resolve_provider_config,
)
from compiler.llm.prompts import (
    DEFAULT_PROMPT_MAX_CHARS,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_NO_HW_RULES,
    SYSTEM_PROMPT_NO_RULES,
    allowlist_block,
    format_history_feedback,
    probe_hardware_summary,
    user_prompt,
)
from compiler.llm.recommendation_engine import recommend_strategy
from compiler.optimization.passes import find_sensitive_quant_nodes
from compiler.optimization.quantizer import count_quantized_ops, quantize_model_bytes
from compiler.pipeline import _host_load_snapshot, _tensor_for_ort_type, compile_and_benchmark, compile_and_benchmark_isolated
from compiler.strategies import Strategy, enumerate_strategy_space, get_strategy, strategy_from_config
from nnc.backends.ort_cpu import OrtCpuBackend

OUT_DIR = REPO_ROOT / "experiments" / "results" / "controlled"
RAW_LAT_DIR = OUT_DIR / "raw_latency"
FIDELITY_DIR = OUT_DIR / "fidelity"


def _check_provider_reachable(base_url: str, model: str, api_key: str) -> None:
    content, _ = _openai_compatible_chat(
        base_url=base_url,
        api_key=api_key,
        model=model,
        system_msg="Reply with JSON {\"ok\": true}.",
        user_msg="ping",
        temperature=0.0,
        response_format={"type": "json_object"},
        timeout_s=30.0,
    )
    if not content:
        raise RuntimeError(f"Empty response from {base_url}")


def _iqr(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    s = sorted(vals)
    q1 = float(np.percentile(s, 25))
    q3 = float(np.percentile(s, 75))
    return q3 - q1


def _bench_repeated(
    model_path: Path,
    *,
    tag: str,
    strategy_obj: Strategy | None = None,
    strategy_name: str | None = None,
    client: Any = None,
    warmup: int,
    iters: int,
    reps: int,
    fidelity_samples: int,
    fidelity_feeds: list[dict[str, np.ndarray]] | None = None,
    fidelity_source: str | None = None,
    min_cosine: float,
    max_latency_ms: float,
    enforce_constraints: bool,
    seed: int,
) -> dict[str, Any]:
    """Run independent repetitions of compile_and_benchmark and aggregate median/IQR."""
    rep_records: list[dict[str, Any]] = []
    p50s: list[float] = []
    p95s: list[float] = []
    p99s: list[float] = []
    means: list[float] = []

    for r in range(reps):
        rec = compile_and_benchmark(
            model_path,
            strategy_obj=strategy_obj,
            strategy_name=strategy_name,
            client=client if r == 0 else None,
            fallback_on_error=True,
            check_fidelity=(r == 0),
            fidelity_samples=fidelity_samples,
            fidelity_feeds=fidelity_feeds,
            fidelity_source=fidelity_source,
            min_cosine=min_cosine,
            max_latency_ms=max_latency_ms,
            enforce_constraints=enforce_constraints,
            warmup=warmup,
            iters=iters,
            seed=seed,
            results_dir=None,
        )
        # Reuse chosen strategy across repetitions 1..reps-1 so reps measure execution variance
        if r == 0 and client is not None and rec["compile"]["ok"]:
            cfg = rec["strategy"].get("config")
            passes = rec["strategy"].get("passes")
            if isinstance(cfg, dict):
                opt = cfg.get("graph_optimization_level", "extended")
                base = "baseline" if opt == "disable" else f"ort_{opt}"
                strategy_obj = strategy_from_config(
                    base,
                    cfg,
                    passes=passes,
                    allow_default_threads=True,
                )
        rep_records.append(rec)
        if rec["compile"]["ok"]:
            lat = rec["benchmark"]["latency_ms"]
            p50s.append(float(lat["p50"]))
            p95s.append(float(lat["p95"]))
            p99s.append(float(lat["p99"]))
            means.append(float(lat["mean"]))

    RAW_LAT_DIR.mkdir(parents=True, exist_ok=True)
    raw_file = RAW_LAT_DIR / f"{tag}.json"
    raw_file.write_text(
        json.dumps(
            {
                "tag": tag,
                "reps": reps,
                "p50_samples": p50s,
                "p95_samples": p95s,
                "p99_samples": p99s,
                "mean_samples": means,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    first = rep_records[0]
    first_bench = first.get("benchmark") or {}
    compile_success = sum(1 for r in rep_records if r["compile"]["ok"]) / len(rep_records)
    return {
        "compile_ok": bool(first["compile"]["ok"]),
        "compile_success_rate": compile_success,
        "compile_error": first["compile"].get("error"),
        "precision_effective": first["compile"].get("precision_effective"),
        "quantized_op_count": first["compile"].get("quantized_op_count"),
        "strategy": first.get("strategy"),
        "timing": first.get("timing"),
        "model_size_mb": first["compile"].get("model_size_mb"),
        "compiled_size_mb": first["compile"].get("compiled_size_mb"),
        "rss_delta_mb": first_bench.get("rss_delta_mb"),
        "loadavg_before": first_bench.get("loadavg_before"),
        "loadavg_after": first_bench.get("loadavg_after"),
        "cpu_freq_mhz": first_bench.get("cpu_freq_mhz"),
        "fidelity": first.get("fidelity"),
        "fidelity_error": first.get("fidelity_error"),
        "constraints": first.get("constraints"),
        "constraint_ok": first.get("constraint_ok"),
        "p50_median_ms": statistics.median(p50s) if p50s else None,
        "p50_iqr_ms": _iqr(p50s) if p50s else None,
        "p95_median_ms": statistics.median(p95s) if p95s else None,
        "p95_iqr_ms": _iqr(p95s) if p95s else None,
        "mean_median_ms": statistics.median(means) if means else None,
        "mean_iqr_ms": _iqr(means) if means else None,
        "p99_supplementary_median_ms": statistics.median(p99s) if p99s else None,
        "raw_latency_file": str(raw_file.relative_to(REPO_ROOT)),
    }


class VariantLlmClient:
    """Configurable LLM client for A1/A1b (GraphContext) and A2/A2b (Hardware) ablations."""

    def __init__(self, *, name: str, model: str, base_url: str, api_key: str, mode: str) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.mode = mode  # "full" | "basic_graph" | "no_graph" | "generic_hw" | "no_hw_priors" | "no_rules"

    def propose(self, summary: Any, *, history_feedback: list[dict[str, Any]] | None = None):
        sys_msg = SYSTEM_PROMPT
        if self.mode in {"basic_graph", "no_graph"}:
            hist = format_history_feedback(history_feedback, model_sha256=summary.sha256)
            if self.mode == "basic_graph":
                legacy = {
                    "source": summary.source,
                    "node_count": summary.node_count,
                    "op_counts": summary.op_counts,
                    "param_count": summary.param_count,
                    "estimated_flops": summary.estimated_flops,
                }
                context_block = f"Graph summary JSON:\n{json.dumps(legacy, separators=(',', ':'))}"
            else:
                model_stem = Path(summary.source).name if summary.source else "model.onnx"
                context_block = f"Model identifier: {model_stem} (graph summary intentionally omitted)"
            prompt = (
                f"{allowlist_block()}\n\n"
                f"Target Hardware: {probe_hardware_summary()}\n"
                "Objective: Minimize P95 inference latency under 80 ms while preserving accuracy (cosine_similarity >= 0.99)\n\n"
                f"{context_block}\n\n"
                f"{hist}\n\nRespond with a single JSON object conforming strictly to the schema."
            )
        elif self.mode in {"generic_hw", "no_hw"}:
            prompt = user_prompt(
                summary,
                hardware="Generic CPU (unknown architecture/cores)",
                history_feedback=history_feedback,
            )
        elif self.mode == "no_hw_priors":
            sys_msg = SYSTEM_PROMPT_NO_HW_RULES
            prompt = user_prompt(
                summary,
                hardware="Generic CPU (unknown architecture/cores)",
                history_feedback=history_feedback,
            )
        elif self.mode == "no_rules":
            sys_msg = SYSTEM_PROMPT_NO_RULES
            prompt = user_prompt(summary, history_feedback=history_feedback)
        else:
            prompt = user_prompt(summary, history_feedback=history_feedback)

        if "qwen3" in self.model.lower():
            prompt = f"{prompt}\n/no_think"

        t0 = time.perf_counter()
        raw, usage = _openai_compatible_chat(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            system_msg=sys_msg,
            user_msg=prompt,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        parsed = _extract_json_object(raw)
        parsed.setdefault("source", f"{self.name}:{self.model}")
        return proposal_from_dict(
            parsed,
            raw_reply=raw,
            decision_ms=(time.perf_counter() - t0) * 1000.0,
            response_model=usage.get("_response_model"),
            prompt_text=prompt,
            prompt_chars=len(prompt),
            prompt_budget_satisfied=(len(prompt) <= DEFAULT_PROMPT_MAX_CHARS),
        )


def _run_llm_shots(
    model_path: Path,
    *,
    model_name: str,
    tag_prefix: str,
    client: Any,
    shots: int,
    use_history: bool,
    warmup: int,
    iters: int,
    reps: int,
    fidelity_samples: int,
    fidelity_feeds: list[dict[str, np.ndarray]] | None,
    fidelity_source: str | None,
    min_cosine: float,
    max_latency_ms: float,
    enforce_constraints: bool,
    seed: int,
) -> dict[str, Any]:
    summary = summarize_graph(load_graph(model_path, check=False))
    history: list[dict[str, Any]] = []
    shot_records: list[dict[str, Any]] = []

    for s_idx in range(1, shots + 1):
        t_rec0 = time.perf_counter()
        rec_obj = recommend_strategy(
            summary,
            client=client,
            history_feedback=(history if use_history else None),
            fallback_on_error=True,
        )
        rec_ms = (time.perf_counter() - t_rec0) * 1000.0
        res = _bench_repeated(
            model_path,
            tag=f"{model_name}_{tag_prefix}_shot{s_idx}",
            strategy_obj=rec_obj.strategy,
            warmup=warmup,
            iters=iters,
            reps=reps,
            fidelity_samples=fidelity_samples,
            fidelity_feeds=fidelity_feeds,
            fidelity_source=fidelity_source,
            min_cosine=min_cosine,
            max_latency_ms=max_latency_ms,
            enforce_constraints=enforce_constraints,
            seed=seed,
        )
        res["shot"] = s_idx
        res["recommend_ms"] = rec_ms
        res["fallback_triggered"] = rec_obj.fallback_triggered
        res["llm_chosen_eval"] = not rec_obj.fallback_triggered
        res["rejection_reason"] = rec_obj.rejection_reason
        if rec_obj.proposal.response_model is not None:
            res["response_model"] = rec_obj.proposal.response_model
        if rec_obj.proposal.prompt_chars is not None:
            res["prompt_chars"] = rec_obj.proposal.prompt_chars
        if rec_obj.proposal.prompt_budget_satisfied is not None:
            res["prompt_budget_satisfied"] = rec_obj.proposal.prompt_budget_satisfied
        if rec_obj.proposal.prompt_text is not None:
            res["prompt_text"] = rec_obj.proposal.prompt_text
        shot_records.append(res)

        # Build history entry matching pipeline schema
        hist_item = {
            "model": {"sha256": summary.sha256},
            "strategy": rec_obj.to_dict(),
            "compile": {"ok": res["compile_ok"]},
            "benchmark": {"latency_ms": {"mean": res["mean_median_ms"], "p95": res["p95_median_ms"]}},
            "fidelity": res["fidelity"],
            "fidelity_error": res["fidelity_error"],
            "constraints": res["constraints"],
            "constraint_ok": res["constraint_ok"],
        }
        history.append(hist_item)

    def _best_up_to(k: int, *, llm_only: bool = False) -> dict[str, Any] | None:
        sub = [
            r
            for r in shot_records[:k]
            if r["compile_ok"]
            and (not enforce_constraints or r["constraint_ok"] is True)
            and r["p95_median_ms"] is not None
            and (not llm_only or not r["fallback_triggered"])
        ]
        if not sub:
            return None
        return min(sub, key=lambda r: float(r["p95_median_ms"]))

    def _best_compiled_up_to(k: int) -> dict[str, Any] | None:
        sub = [
            r for r in shot_records[:k]
            if r["compile_ok"] and r["p95_median_ms"] is not None
        ]
        if not sub:
            return None
        return min(sub, key=lambda r: float(r["p95_median_ms"]))

    fallback_count = sum(1 for r in shot_records if r["fallback_triggered"])
    return {
        "shots": shot_records,
        "valid_rate": (len(shot_records) - fallback_count) / len(shot_records),
        "llm_chosen_evals": len(shot_records) - fallback_count,
        "fallback_count": fallback_count,
        "compile_success_rate": sum(1 for r in shot_records if r["compile_ok"]) / len(shot_records),
        "unique_configs": len({json.dumps(r["strategy"].get("config"), sort_keys=True) for r in shot_records if r.get("strategy")}),
        "best_1shot": _best_up_to(1),
        "best_3shot": _best_up_to(min(3, shots)),
        "best_5shot": _best_up_to(shots),
        "best_llm_only_1shot": _best_up_to(1, llm_only=True),
        "best_llm_only_3shot": _best_up_to(min(3, shots), llm_only=True),
        "best_llm_only_5shot": _best_up_to(shots, llm_only=True),
        "best_compiled_1shot": _best_compiled_up_to(1),
        "best_compiled_3shot": _best_compiled_up_to(min(3, shots)),
        "best_compiled_5shot": _best_compiled_up_to(shots),
    }


def _yolo_coco128_feeds(model_path: Path, coco_dir: Path, n_samples: int) -> list[dict[str, np.ndarray]] | None:
    if not coco_dir.is_dir():
        return None
    from PIL import Image

    imgs = sorted(coco_dir.glob("*.jpg"))[:n_samples]
    if not imgs:
        return None
    model = onnx.load(str(model_path))
    inits = {i.name for i in model.graph.initializer}
    inp = next(i for i in model.graph.input if i.name not in inits)
    feeds: list[dict[str, np.ndarray]] = []
    for p in imgs:
        with Image.open(p) as im:
            feeds.append({inp.name: letterbox_pil(im, (640, 640))})
    return feeds


def run_quantization_study(cfg: dict[str, Any]) -> dict[str, Any]:
    qcfg = cfg["quantization"]
    coco_yaml = REPO_ROOT / qcfg["coco128_yaml"]
    coco_imgs = REPO_ROOT / qcfg["coco128_images"]
    calib_imgs = sorted(coco_imgs.glob("*.jpg"))[: int(qcfg["calibration_samples"])]
    mpath = REPO_ROOT / "experiments" / "models" / f"{qcfg['primary_model']}.onnx"
    raw_bytes = mpath.read_bytes()
    model_proto = onnx.load_from_string(raw_bytes)
    excluded = find_sensitive_quant_nodes(model_proto)
    backend = OrtCpuBackend()

    fid_feeds = _yolo_coco128_feeds(mpath, coco_imgs, int(cfg["fidelity"]["samples"]))
    ref_sess = backend.compile(raw_bytes, graph_opt="disable")
    ref_outs = [backend.infer(ref_sess, f) for f in (fid_feeds or [])]

    rows: list[dict[str, Any]] = []
    for prec in ("fp32", "int8_dynamic", "int8_static"):
        q_bytes = quantize_model_bytes(
            raw_bytes,
            prec,
            calibration_images=calib_imgs if prec == "int8_static" else None,
            exclude_sensitive_nodes=True,
        )
        out_onnx = OUT_DIR / f"{qcfg['primary_model']}_{prec}.onnx"
        out_onnx.write_bytes(q_bytes)

        compiled = backend.compile(q_bytes, graph_opt="extended")
        sess_in = compiled.session.get_inputs()[0]
        shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in sess_in.shape]
        rng = np.random.default_rng(int(cfg["seed"]))
        feed = {sess_in.name: _tensor_for_ort_type(str(sess_in.type), shape, rng)}
        for _ in range(int(cfg["benchmark"]["warmup_iterations"])):
            backend.infer(compiled, feed)
        samples: list[float] = []
        for _ in range(int(cfg["benchmark"]["measured_iterations"])):
            t0 = time.perf_counter()
            backend.infer(compiled, feed)
            samples.append((time.perf_counter() - t0) * 1000.0)
        ordered = sorted(samples)
        p50 = float(ordered[len(ordered) // 2])
        p95 = float(ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))])
        mean = float(sum(ordered) / len(ordered))

        fidelity = None
        if fid_feeds:
            cand_outs = [backend.infer(compiled, f) for f in fid_feeds]
            fidelity = compare_outputs_multi(ref_outs, cand_outs)
            fidelity["input_source"] = "coco128"

        q_op_count = count_quantized_ops(q_bytes)
        iso_peak_rss_mb: float | None = None
        try:
            iso_rec = compile_and_benchmark_isolated(
                out_onnx,
                strategy_name="ort_extended",
                check_fidelity=False,
                warmup=1,
                iters=2,
            )
            iso_peak_rss_mb = (iso_rec.get("benchmark") or {}).get("peak_rss_mb")
        except Exception:
            iso_peak_rss_mb = None

        acc = evaluate_yolo_map(out_onnx, data_yaml=coco_yaml, imgsz=640, conf=0.001, iou=0.7, batch=1)
        rows.append(
            {
                "model": qcfg["primary_model"],
                "precision": prec,
                "precision_effective": (
                    "fp32"
                    if prec == "fp32"
                    else (prec if q_op_count > 0 else "fp32 (no ops quantized)")
                ),
                "quantized_op_count": q_op_count,
                "model_size_mb": round(len(raw_bytes) / (1024.0 * 1024.0), 4),
                "compiled_size_mb": round(len(q_bytes) / (1024.0 * 1024.0), 4),
                "excluded_sensitive_nodes_count": 0 if prec == "fp32" else len(excluded),
                "calibration_dataset": str(coco_imgs.relative_to(REPO_ROOT)) if prec == "int8_static" else None,
                "calibration_sample_count": len(calib_imgs) if prec == "int8_static" else 0,
                "mean_latency_ms": mean,
                "p50_latency_ms": p50,
                "p95_latency_ms": p95,
                "isolated_peak_rss_mb": iso_peak_rss_mb,
                "fidelity": fidelity,
                "accuracy": acc,
            }
        )
        print(
            f"  [QUANT] {qcfg['primary_model']} {prec:12s}: p50={p50:.2f}ms p95={p95:.2f}ms "
            f"size={rows[-1]['compiled_size_mb']:.2f}MB mAP50={acc.get('map50')}",
            flush=True,
        )
    return {"model": qcfg["primary_model"], "results": rows}


def main() -> int:
    """Execute the controlled benchmark, ablation, and quantization suite."""
    global OUT_DIR, RAW_LAT_DIR, FIDELITY_DIR
    parser = argparse.ArgumentParser(description="Run controlled benchmarks, ablations, and quantization study")
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "configs" / "benchmark_suite.yaml"))
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="Output directory for benchmark JSONs and plots")
    parser.add_argument("--provider", default="", help="Provider preset (gemini, groq, openai, ollama) or custom OpenAI-compatible name")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--pin-cores", type=int, default=4, help="Pin process to first N available CPUs when supported (0 disables)")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-quant", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT_DIR = Path(args.out_dir)
    RAW_LAT_DIR = OUT_DIR / "raw_latency"
    FIDELITY_DIR = OUT_DIR / "fidelity"

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    provider = args.provider or cfg["provider"]["default"]
    cfg_model = str(cfg["provider"].get(f"{provider}_model", "") or "")
    base_url, llm_model, api_key = resolve_provider_config(provider, model=args.model or cfg_model, base_url=args.base_url)
    _check_provider_reachable(base_url, llm_model, api_key)
    print(f"[PREFLIGHT OK] provider={provider} model={llm_model}", flush=True)

    pinned_cores: list[int] | None = None
    if args.pin_cores > 0 and hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        try:
            avail_cores = sorted(os.sched_getaffinity(0))
            if len(avail_cores) >= args.pin_cores:
                target_cores = set(avail_cores[: args.pin_cores])
                os.sched_setaffinity(0, target_cores)
                pinned_cores = sorted(os.sched_getaffinity(0))
        except OSError:
            pinned_cores = None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench_path = OUT_DIR / "benchmarks.json"
    abl_path = OUT_DIR / "ablations.json"
    quant_path = OUT_DIR / "quantization.json"

    warmup = int(cfg["benchmark"]["warmup_iterations"])
    iters = int(cfg["benchmark"]["measured_iterations"])
    reps = int(cfg["benchmark"]["independent_repetitions"])
    fid_n = int(cfg["fidelity"]["samples"])
    min_cos = float(cfg["constraints"]["min_cosine"])
    max_lat = float(cfg["constraints"]["max_latency_ms"])
    enforce = bool(cfg["constraints"]["enforce_constraints"])
    seed = int(cfg["seed"])

    try:
        affinity = sorted(os.sched_getaffinity(0))
    except Exception:
        affinity = None

    benchmarks_out: dict[str, Any] = (
        json.loads(bench_path.read_text())
        if (bench_path.is_file() and not args.force)
        else {
            "provider": provider,
            "llm_model": llm_model,
            "host_environment": {
                "cpu_affinity": affinity,
                "pinned_cores": pinned_cores,
                "initial_load": _host_load_snapshot(),
            },
            "models": {},
        }
    )
    ablations_out: dict[str, Any] = (
        json.loads(abl_path.read_text()) if (abl_path.is_file() and not args.force) else {"provider": provider, "llm_model": llm_model, "models": {}}
    )

    coco_imgs = REPO_ROOT / cfg["quantization"]["coco128_images"]
    space = enumerate_strategy_space(include_tensorrt=False, include_fp16=False, include_int8_static=False, only_available_eps=True)
    llm_client = HostedStructuredLlmClient(model=llm_model, base_url=base_url, api_key=api_key)
    rules_client = PromptRulesClient()

    for m_cfg in cfg["models"]:
        m_name = m_cfg["name"]
        m_path = REPO_ROOT / m_cfg["path"]
        fid_feeds = _yolo_coco128_feeds(m_path, coco_imgs, fid_n) if m_cfg["task"] == "detection" else None
        fid_src = "coco128" if fid_feeds is not None else "synthetic"

        if m_name not in benchmarks_out["models"]:
            print(f"\n=== Benchmarking {m_name} ===", flush=True)
            e1 = _bench_repeated(m_path, tag=f"{m_name}_E1", strategy_name="baseline", warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
            e2 = _bench_repeated(m_path, tag=f"{m_name}_E2", strategy_name="ort_all", warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
            e3 = _bench_repeated(m_path, tag=f"{m_name}_E3", client=HeuristicLlmClient(), warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
            e3b = _run_llm_shots(m_path, model_name=m_name, tag_prefix="E3b_prompt_rules", client=rules_client, shots=3, use_history=True, warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)

            # E4: Random Search (8 valid trials)
            rng = random.Random(seed)
            pool = list(space)
            rng.shuffle(pool)
            e4_trials: list[dict[str, Any]] = []
            valid_trials = 0
            for idx, strat in enumerate(pool):
                if valid_trials >= int(cfg["search"]["random_valid_trials"]):
                    break
                tr = _bench_repeated(m_path, tag=f"{m_name}_E4_t{idx}", strategy_obj=strat, warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
                e4_trials.append(tr)
                if tr["compile_ok"]:
                    valid_trials += 1
            eligible_e4 = [t for t in e4_trials if t["compile_ok"] and t["constraint_ok"] is True and t["p95_median_ms"] is not None]
            compiled_e4 = [t for t in e4_trials if t["compile_ok"] and t["p95_median_ms"] is not None]
            e4_best = min(eligible_e4, key=lambda t: float(t["p95_median_ms"])) if eligible_e4 else None
            e4_best_compiled = min(compiled_e4, key=lambda t: float(t["p95_median_ms"])) if compiled_e4 else None

            # E5: 5-shot LLM-guided
            e5 = _run_llm_shots(m_path, model_name=m_name, tag_prefix="E5", client=llm_client, shots=int(cfg["search"]["llm_shots"]), use_history=True, warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)

            # Matched-block reference_best (no clamping!)
            cand_p95s = [
                x["p95_median_ms"]
                for x in (e1, e2, e3, e3b["best_3shot"], e4_best or e4_best_compiled, e5["best_5shot"] or e5["best_compiled_5shot"])
                if x is not None and x.get("p95_median_ms") is not None
            ]
            ref_best = min(cand_p95s) if cand_p95s else None

            benchmarks_out["models"][m_name] = {
                "model_path": m_cfg["path"],
                "sha256": load_graph(m_path, check=False).sha256,
                "reference_best_label": "best_observed_across_matched_block",
                "reference_best_p95_ms": ref_best,
                "E1_unoptimized_ort": e1,
                "E2_fixed_ort_all": e2,
                "E3_heuristic": e3,
                "E3b_prompt_rules": e3b,
                "E4_random_search": {
                    "attempts": len(e4_trials),
                    "valid_trials": valid_trials,
                    "compile_failures": sum(1 for t in e4_trials if not t["compile_ok"]),
                    "best": e4_best,
                    "best_compiled": e4_best_compiled,
                },
                "E5_llm_guided": e5,
            }
            bench_path.write_text(json.dumps(benchmarks_out, indent=2) + "\n", encoding="utf-8")
            print(f"  [SAVED] {m_name} benchmarks", flush=True)

        if not args.skip_ablation and m_name not in ablations_out["models"]:
            print(f"\n=== Ablations {m_name} ===", flush=True)
            a3 = _run_llm_shots(m_path, model_name=m_name, tag_prefix="A3_no_hist", client=llm_client, shots=3, use_history=False, warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
            a1 = _run_llm_shots(m_path, model_name=m_name, tag_prefix="A1_basic_graph", client=VariantLlmClient(name="ablation_basic_graph", model=llm_model, base_url=base_url, api_key=api_key, mode="basic_graph"), shots=3, use_history=True, warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
            a1b = _run_llm_shots(m_path, model_name=m_name, tag_prefix="A1b_no_graph", client=VariantLlmClient(name="ablation_no_graph", model=llm_model, base_url=base_url, api_key=api_key, mode="no_graph"), shots=3, use_history=True, warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
            a2 = _run_llm_shots(m_path, model_name=m_name, tag_prefix="A2_generic_hw", client=VariantLlmClient(name="ablation_generic_hw", model=llm_model, base_url=base_url, api_key=api_key, mode="generic_hw"), shots=3, use_history=True, warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
            a2b = _run_llm_shots(m_path, model_name=m_name, tag_prefix="A2b_no_hw_priors", client=VariantLlmClient(name="ablation_no_hw_priors", model=llm_model, base_url=base_url, api_key=api_key, mode="no_hw_priors"), shots=3, use_history=True, warmup=warmup, iters=iters, reps=reps, fidelity_samples=fid_n, fidelity_feeds=fid_feeds, fidelity_source=fid_src, min_cosine=min_cos, max_latency_ms=max_lat, enforce_constraints=enforce, seed=seed)
            ablations_out["models"][m_name] = {
                "A1_basic_graph": a1,
                "A1b_no_graph": a1b,
                "A2_generic_hw": a2,
                "A2b_no_hw_priors": a2b,
                "A3_no_history": a3,
            }
            abl_path.write_text(json.dumps(ablations_out, indent=2) + "\n", encoding="utf-8")
            print(f"  [SAVED] {m_name} ablations", flush=True)

    if not args.skip_quant and (not quant_path.is_file() or args.force):
        print("\n=== Running Quantization Study ===", flush=True)
        qres = run_quantization_study(cfg)
        quant_path.write_text(json.dumps(qres, indent=2) + "\n", encoding="utf-8")
        print(f"[SAVED] {quant_path}", flush=True)

    print("\n[DONE] Controlled benchmark suite complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
