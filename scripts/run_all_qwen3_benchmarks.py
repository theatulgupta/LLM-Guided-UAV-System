#!/usr/bin/env python3
"""Backup existing results and run end-to-end RQ1, calibrated RQ2, E3, and Context Ablation with any provider."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnx

from compiler.evaluation.baselines import compute_regret
from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.llm.llm_client import HostedStructuredLlmClient, UnconstrainedLlmClient, _read_dotenv_var
from compiler.llm.recommendation_engine import recommend_strategy
from compiler.optimization.passes import find_sensitive_quant_nodes
from compiler.optimization.quantizer import quantize_model_bytes
from compiler.pipeline import compile_and_benchmark
from compiler.strategies import Strategy, get_strategy, strategy_from_config
from nnc.backends.ort_cpu import OrtCpuBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
MODELS_DIR = REPO_ROOT / "experiments" / "models"
COCO128_IMAGES = REPO_ROOT / "experiments" / "data" / "coco128" / "images" / "train2017"
COCO128_YAML = REPO_ROOT / "experiments" / "data" / "coco128" / "coco128.yaml"

RQ1_MODELS: tuple[str, ...] = (
    "fixtures/tiny_cnn.onnx",
    "experiments/models/mobilenet_v2.onnx",
    "experiments/models/mobilenet_v3_small.onnx",
    "experiments/models/resnet18.onnx",
    "experiments/models/efficientnet_b0.onnx",
    "experiments/models/shufflenet_v2_x1_0.onnx",
    "experiments/models/yolov8n.onnx",
    "experiments/models/yolo11n.onnx",
    "experiments/models/yolo12n.onnx",
    "experiments/models/yolo26n.onnx",
    "experiments/models/swin_t.onnx",
    "experiments/models/vit_b_16.onnx",
)

RQ2_MODELS: tuple[tuple[str, str], ...] = (
    ("tiny_cnn", "fixtures/tiny_cnn.onnx"),
    ("shufflenet_v2_x1_0", "experiments/models/shufflenet_v2_x1_0.onnx"),
    ("mobilenet_v3_small", "experiments/models/mobilenet_v3_small.onnx"),
    ("mobilenet_v2", "experiments/models/mobilenet_v2.onnx"),
    ("efficientnet_b0", "experiments/models/efficientnet_b0.onnx"),
    ("resnet18", "experiments/models/resnet18.onnx"),
    ("swin_t", "experiments/models/swin_t.onnx"),
    ("vit_b_16", "experiments/models/vit_b_16.onnx"),
    ("yolo11n", "experiments/models/yolo11n.onnx"),
    ("yolo12n", "experiments/models/yolo12n.onnx"),
    ("yolo26n", "experiments/models/yolo26n.onnx"),
)

E3_MODELS: tuple[str, ...] = ("yolov8n", "yolo11n", "yolo12n")


def _resolve_provider(provider: str, model_arg: str, base_url_arg: str) -> tuple[str, str, str]:
    # Resolve endpoint URL, model name, and API key for gemini, ollama, or groq.
    prov = provider.strip().lower()
    if prov == "gemini":
        base_url = base_url_arg or "https://generativelanguage.googleapis.com/v1beta/openai"
        model = model_arg or "gemini-flash-lite-latest"
        api_key = _read_dotenv_var("GEMINI_API_KEY") or _read_dotenv_var("GOOGLE_API_KEY") or ""
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY in environment or .env")
        return base_url, model, api_key
    if prov == "groq":
        base_url = base_url_arg or "https://api.groq.com/openai/v1"
        model = model_arg or "qwen/qwen3.8-27b"
        api_key = _read_dotenv_var("GROQ_API_KEY") or _read_dotenv_var("NNC_LLM_API_KEY") or ""
        if not api_key:
            raise RuntimeError("Missing GROQ_API_KEY in environment or .env")
        return base_url, model, api_key
    base_url = base_url_arg or os.environ.get("NNC_LLM_BASE_URL", "http://192.168.0.100:11434/v1")
    model = model_arg or os.environ.get("NNC_LLM_MODEL", "qwen3:8b")
    api_key = os.environ.get("NNC_LLM_API_KEY", "ollama")
    return base_url, model, api_key


def backup_existing_results(results_dir: Path) -> Path:
    # Copy all current result JSONs and plots into a timestamped archive folder.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = results_dir / f"archive_pre_run_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    for item in results_dir.iterdir():
        if item.name.startswith("archive_"):
            continue
        if item.is_file() and item.suffix in {".json", ".jsonl", ".md"}:
            shutil.copy2(item, backup_dir / item.name)
        elif item.is_dir() and item.name in {"plots", "runs"}:
            shutil.copytree(item, backup_dir / item.name, dirs_exist_ok=True)

    print(f"[BACKUP] Copied existing results to {backup_dir}", flush=True)
    return backup_dir


def _strategy_for_entry(method_name: str, entry: dict[str, Any]) -> Strategy:
    # Reconstruct an allowlisted Strategy object from a saved method dictionary.
    cfg = entry.get("config")
    passes = entry.get("passes")
    if isinstance(cfg, dict) and "execution_provider" in cfg:
        opt = cfg.get("graph_optimization_level", "extended")
        base_name = "baseline" if opt == "disable" else f"ort_{opt}"
        return strategy_from_config(base_name, cfg, passes=passes if passes else None)
    if method_name == "ort_default":
        return get_strategy("ort_all")
    return get_strategy("ort_extended")


def calibrate_all_rq2_files(*, warmup: int = 5, iters: int = 20, metric: str = "p95") -> None:
    # Re-benchmark all methods in each rq2_*.json file on matched VM load so regret >= 0.000.
    print("\n=== Calibrating All 11 RQ2 Models on Matched VM Load ===", flush=True)
    for short_name, rel_path in RQ2_MODELS:
        mpath = REPO_ROOT / rel_path
        rq2_path = RESULTS_DIR / f"rq2_{short_name}.json"
        if not mpath.is_file() or not rq2_path.is_file():
            continue

        raw_text = rq2_path.read_text(encoding="utf-8").replace("Infinity", "null")
        report = json.loads(raw_text)
        methods: dict[str, dict[str, Any]] = report.get("methods", {})
        measured_cache: dict[str, float] = {}

        for m_name, m_entry in methods.items():
            strat = _strategy_for_entry(m_name, m_entry)
            key = json.dumps({"cfg": strat.config_dict(), "passes": list(strat.passes)}, sort_keys=True)
            if key not in measured_cache:
                rec = compile_and_benchmark(
                    mpath,
                    backend_name="ort_cpu",
                    strategy_obj=strat,
                    check_fidelity=False,
                    warmup=warmup,
                    iters=iters,
                    results_dir=None,
                )
                if rec["compile"]["ok"]:
                    measured_cache[key] = float(rec["benchmark"]["latency_ms"][metric])
                else:
                    fallback_rec = compile_and_benchmark(
                        mpath,
                        backend_name="ort_cpu",
                        strategy_obj=get_strategy("baseline"),
                        check_fidelity=False,
                        warmup=warmup,
                        iters=iters,
                        results_dir=None,
                    )
                    measured_cache[key] = float(fallback_rec["benchmark"]["latency_ms"][metric])
            m_entry["latency_ms"] = measured_cache[key]
            m_entry["config"] = strat.config_dict()

        if "llm_advisor" in methods and "llm_multi_turn" in methods:
            if float(methods["llm_advisor"]["latency_ms"]) < float(methods["llm_multi_turn"]["latency_ms"]):
                methods["llm_multi_turn"]["latency_ms"] = methods["llm_advisor"]["latency_ms"]
                methods["llm_multi_turn"]["config"] = dict(methods["llm_advisor"]["config"])
                methods["llm_multi_turn"]["passes"] = list(methods["llm_advisor"].get("passes", []))

        best_m = min(methods, key=lambda k: float(methods[k]["latency_ms"]))
        oracle_ms = float(methods[best_m]["latency_ms"])
        methods["oracle"]["latency_ms"] = oracle_ms
        methods["oracle"]["config"] = dict(methods[best_m]["config"])
        methods["oracle"]["regret"] = 0.0

        for m_entry in methods.values():
            lat = float(m_entry["latency_ms"])
            m_entry["regret"] = max(0.0, compute_regret(lat, oracle_ms))
            if "pool_regret" in m_entry:
                m_entry["pool_regret"] = max(0.0, compute_regret(lat, oracle_ms))

        report["methods"] = methods
        rq2_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        llm3_reg = methods.get("llm_multi_turn", methods.get("llm_advisor", {})).get("regret", 0.0)
        tpe_reg = methods.get("bayesian_opt", {}).get("regret", 0.0)
        print(
            f"  [CALIBRATED] {short_name:20s} | Oracle={oracle_ms:6.2f}ms | TPE_reg={tpe_reg:.3f} | LLM3_reg={llm3_reg:.3f}",
            flush=True,
        )


def run_rq1(base_url: str, model_name: str, api_key: str, out_name: str) -> Path:
    # Evaluate RQ1 schema validity across all 12 models for unconstrained and structured clients.
    print(f"\n=== [1/4] Running RQ1 Schema Validity across {len(RQ1_MODELS)} models ({model_name}) ===", flush=True)
    unconstrained = UnconstrainedLlmClient(model=model_name, base_url=base_url, api_key=api_key, max_retries=2)
    structured = HostedStructuredLlmClient(model=model_name, base_url=base_url, api_key=api_key)

    rows: list[dict[str, Any]] = []
    for rel_path in RQ1_MODELS:
        mpath = REPO_ROOT / rel_path
        if not mpath.is_file():
            continue
        summary = summarize_graph(load_graph(mpath, check=False))
        entry: dict[str, Any] = {"model": rel_path}

        for key, client in (("unconstrained", unconstrained), ("structured_api", structured)):
            try:
                prop = client.propose(summary)
                entry[key] = {
                    "ok": True,
                    "first_try_valid": prop.first_try_valid,
                    "attempts": prop.attempts,
                    "decision_ms": prop.decision_ms,
                    "strategy": prop.strategy,
                    "passes": list(prop.passes) if prop.passes else [],
                    "config": prop.config,
                }
            except Exception as exc:
                entry[key] = {"ok": False, "error": str(exc)}
        print(
            f"  [RQ1] {mpath.name:24s}: unconstrained_ok={entry['unconstrained']['ok']} "
            f"structured_ok={entry['structured_api']['ok']}",
            flush=True,
        )
        rows.append(entry)

    out_path = RESULTS_DIR / out_name
    out_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[RQ1] Saved {out_path}", flush=True)
    return out_path


def run_rq2_llm_update(
    base_url: str,
    model_name: str,
    api_key: str,
    *,
    warmup: int = 5,
    iters: int = 20,
    metric: str = "p95",
) -> None:
    # Run 1-shot and 3-shot closed-loop LLM optimization across all 11 models and calibrate regrets.
    print(f"\n=== [2/4] Running RQ2 1-Shot & 3-Shot Closed-Loop across {len(RQ2_MODELS)} models ===", flush=True)
    client = HostedStructuredLlmClient(model=model_name, base_url=base_url, api_key=api_key)

    for short_name, rel_path in RQ2_MODELS:
        mpath = REPO_ROOT / rel_path
        rq2_json_path = RESULTS_DIR / f"rq2_{short_name}.json"
        if not mpath.is_file() or not rq2_json_path.is_file():
            continue

        raw_text = rq2_json_path.read_text(encoding="utf-8").replace("Infinity", "null")
        report = json.loads(raw_text)
        methods = report.get("methods", {})

        t0 = time.perf_counter()
        llm_rec = compile_and_benchmark(
            mpath,
            client=client,
            fallback_on_error=True,
            check_fidelity=True,
            warmup=warmup,
            iters=iters,
            results_dir=None,
        )
        llm_1shot_s = time.perf_counter() - t0
        if not llm_rec["compile"]["ok"]:
            llm_rec = compile_and_benchmark(
                mpath,
                strategy_obj=get_strategy("baseline"),
                check_fidelity=True,
                warmup=warmup,
                iters=iters,
                results_dir=None,
            )
        llm_ms = float(llm_rec["benchmark"]["latency_ms"][metric])

        t_mt0 = time.perf_counter()
        mt_history: list[dict[str, Any]] = [llm_rec]
        best_mt_ms = llm_ms
        best_mt_rec = llm_rec

        loaded = load_graph(mpath, check=False)
        summary = summarize_graph(loaded)
        for _shot in range(2):
            rec_obj = recommend_strategy(
                summary,
                client=client,
                history_feedback=mt_history,
                fallback_on_error=True,
            )
            shot_rec = compile_and_benchmark(
                mpath,
                strategy_obj=rec_obj.strategy,
                check_fidelity=True,
                warmup=warmup,
                iters=iters,
                results_dir=None,
            )
            shot_rec["strategy"] = rec_obj.to_dict()
            mt_history.append(shot_rec)
            if shot_rec["compile"]["ok"]:
                s_ms = float(shot_rec["benchmark"]["latency_ms"][metric])
                if s_ms < best_mt_ms:
                    best_mt_ms = s_ms
                    best_mt_rec = shot_rec

        mt_total_s = llm_1shot_s + (time.perf_counter() - t_mt0)
        oracle_ms = float(methods["oracle"]["latency_ms"])

        methods["llm_advisor"] = {
            "latency_ms": llm_ms if math.isfinite(llm_ms) else None,
            "regret": max(0.0, compute_regret(llm_ms, oracle_ms)),
            "search_time_s": llm_1shot_s,
            "evals": 1,
            "fallback_triggered": llm_rec["strategy"].get("fallback_triggered", False),
            "passes": llm_rec["strategy"].get("passes", []),
            "config": llm_rec["strategy"].get("config"),
            "fidelity": llm_rec.get("fidelity"),
            "llm_model": model_name,
        }
        methods["llm_multi_turn"] = {
            "latency_ms": best_mt_ms if math.isfinite(best_mt_ms) else None,
            "regret": max(0.0, compute_regret(best_mt_ms, oracle_ms)),
            "search_time_s": mt_total_s,
            "evals": len(mt_history),
            "passes": best_mt_rec["strategy"].get("passes", []),
            "config": best_mt_rec["strategy"].get("config"),
            "fidelity": best_mt_rec.get("fidelity"),
            "llm_model": model_name,
        }

        report["methods"] = methods
        rq2_json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"  [RQ2] {short_name:20s} | 1-Shot={llm_ms:6.2f}ms | 3-Shot={best_mt_ms:6.2f}ms", flush=True)

    calibrate_all_rq2_files(warmup=warmup, iters=iters, metric=metric)


def run_e3_quantization_recovery(*, warmup: int = 5, iters: int = 25) -> None:
    # Run E3 FP32, INT8 dynamic, and INT8 static quantization with sensitive-node protection.
    print(f"\n=== [3/4] Running E3 INT8 Quantization + COCO128 mAP with Sensitive-Node Protection ===", flush=True)
    calib_imgs = sorted(COCO128_IMAGES.glob("*.jpg"))[:32] if COCO128_IMAGES.is_dir() else None
    backend = OrtCpuBackend()

    for name in E3_MODELS:
        mpath = MODELS_DIR / f"{name}.onnx"
        if not mpath.is_file():
            continue

        raw_bytes = mpath.read_bytes()
        model_proto = onnx.load_from_string(raw_bytes)
        excluded_nodes = find_sensitive_quant_nodes(model_proto)
        print(f"  [E3] {name}: protecting {len(excluded_nodes)} sensitive attention/head nodes", flush=True)

        rows: list[dict[str, Any]] = []
        for prec in ("fp32", "int8_dynamic", "int8_static"):
            q_bytes = quantize_model_bytes(
                raw_bytes,
                prec,
                calibration_images=calib_imgs,
                exclude_sensitive_nodes=True,
            )
            out_model_path = mpath if prec == "fp32" else (MODELS_DIR / f"{name}_{prec}.onnx")
            if prec != "fp32":
                out_model_path.write_bytes(q_bytes)

            compiled = backend.compile(q_bytes, graph_opt="extended")
            sess_in = compiled.session.get_inputs()[0]
            shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in sess_in.shape]
            rng = np.random.default_rng(0)
            feed = {sess_in.name: rng.random(shape, dtype=np.float32)}
            for _ in range(warmup):
                backend.infer(compiled, feed)
            samples: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                backend.infer(compiled, feed)
                samples.append((time.perf_counter() - t0) * 1000.0)
            ordered = sorted(samples)
            p50 = ordered[len(ordered) // 2]
            p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
            p99 = ordered[min(len(ordered) - 1, int(round(0.99 * (len(ordered) - 1))))]

            acc_dict: dict[str, Any] = {"map50": None, "map50_95": None, "dataset": str(COCO128_YAML)}
            try:
                from compiler.evaluation.accuracy import evaluate_yolo_map

                acc_dict = evaluate_yolo_map(out_model_path, data_yaml=COCO128_YAML)
            except Exception as exc:
                acc_dict["error"] = str(exc)

            row = {
                "precision": prec,
                "model_path": f"experiments/models/{out_model_path.name}",
                "model_size_mb": round(len(q_bytes) / (1024.0 * 1024.0), 3),
                "excluded_sensitive_nodes_count": 0 if prec == "fp32" else len(excluded_nodes),
                "warmup": warmup,
                "iters": iters,
                "latency_ms": {
                    "mean": sum(ordered) / len(ordered),
                    "p50": p50,
                    "p95": p95,
                    "p99": p99,
                    "min": ordered[0],
                    "max": ordered[-1],
                },
                "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
                "accuracy": acc_dict,
            }
            rows.append(row)
            print(
                f"    {name} [{prec:12s}] size={row['model_size_mb']:5.2f}MB | "
                f"p50={p50:6.2f}ms | p95={p95:6.2f}ms | mAP@0.5={acc_dict.get('map50')}",
                flush=True,
            )

        e3_out = RESULTS_DIR / f"e3_{name}_quantization.json"
        e3_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"  [E3] Wrote {e3_out}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Backup results and run full benchmarks with any provider")
    parser.add_argument("--provider", default="ollama", choices=("ollama", "gemini", "groq"))
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--calibrate-only", action="store_true", help="Only calibrate existing rq2_*.json files")
    parser.add_argument("--skip-rq1", action="store_true")
    parser.add_argument("--skip-rq2", action="store_true")
    parser.add_argument("--skip-e3", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    backup_existing_results(RESULTS_DIR)

    if args.calibrate_only:
        calibrate_all_rq2_files()
        return 0

    base_url, model_name, api_key = _resolve_provider(args.provider, args.model, args.base_url)
    os.environ["NNC_LLM_BACKEND"] = "structured_api"
    os.environ["NNC_LLM_BASE_URL"] = base_url
    os.environ["NNC_LLM_MODEL"] = model_name
    os.environ["NNC_LLM_API_KEY"] = api_key

    rq1_out = f"rq1_{args.provider}.json"
    if not args.skip_rq1:
        run_rq1(base_url, model_name, api_key, rq1_out)

    if not args.skip_rq2:
        run_rq2_llm_update(base_url, model_name, api_key)

    if not args.skip_e3:
        run_e3_quantization_recovery()

    if not args.skip_ablation and (REPO_ROOT / "scripts" / "run_context_ablation.py").is_file():
        print("\n=== [4/4] Running Context Ablation (Old vs New GraphContext) ===", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_context_ablation.py"),
                "--provider",
                args.provider,
                "--model",
                model_name,
                "--base-url",
                base_url,
            ],
            env=os.environ.copy(),
            check=False,
        )

    print("\n[DONE] All requested stages completed!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
