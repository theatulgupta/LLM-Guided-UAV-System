"""Command-line interface: fixture, analyze, recommend, compile, baseline."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from compiler.config import get_settings
from compiler.errors import UnknownStrategyError
from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.history import append_history, write_run_json
from compiler.llm.prompts import user_prompt
from compiler.llm.recommendation_engine import recommend_strategy
from compiler.parsers.tiny_cnn import flatten_features, write_tiny_cnn
from compiler.pipeline import compile_and_benchmark, get_backend
from compiler.schema_validate import SchemaError, validate_llm_proposal
from compiler.strategies import ALLOWED_STRATEGY_NAMES
from compiler.utils import utc_now_iso
from nnc.artifact import benchmark_artifact, load_ort_artifact
from nnc.probe import probe_host

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = REPO_ROOT / "fixtures" / "tiny_cnn.onnx"
DEFAULT_RESULTS = REPO_ROOT / get_settings().results_dir


def _print(data: object) -> None:
    # Print deterministic JSON output to stdout.
    json.dump(data, sys.stdout, indent=2, sort_keys=True, default=str)
    sys.stdout.write("\n")


def cmd_emit_fixture(args: argparse.Namespace) -> int:
    # Generate the deterministic tiny CNN ONNX test fixture.
    path = write_tiny_cnn(
        Path(args.out),
        gemm_k=args.gemm_k,
        validate=not args.broken,
    )
    _print(
        {
            "path": str(path),
            "flatten_k": flatten_features(),
            "gemm_k": args.gemm_k or flatten_features(),
            "broken": bool(args.broken),
        }
    )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    # Load an ONNX model and print its static graph summary.
    loaded = load_graph(Path(args.model))
    summary = summarize_graph(loaded)
    _print(summary.to_dict())
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    # Produce and validate a schema-bound strategy recommendation.
    loaded = load_graph(Path(args.model))
    summary = summarize_graph(loaded)
    rec = recommend_strategy(summary, override=args.strategy)
    payload = rec.to_dict()
    proposal_check = {
        "strategy": payload["strategy"],
        "rationale": payload["rationale"],
        "source": payload["source"],
    }
    if payload.get("config") is not None:
        proposal_check["config"] = payload["config"]
    if payload.get("passes") is not None:
        proposal_check["passes"] = payload["passes"]
    validate_llm_proposal(proposal_check, allow_default_threads=(args.strategy is not None))
    if args.show_prompt:
        payload["prompt"] = user_prompt(summary)
    _print(payload)
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    # Run synthetic inference timings on an ONNX artifact via ORT CPU.
    artifact = load_ort_artifact(Path(args.model), graph_opt=args.graph_opt)
    record = benchmark_artifact(artifact, warmup=args.warmup, iters=args.iters)
    _print(record)
    return 0 if record["latency_ms"]["mean"] > 0 else 1


def cmd_compile(args: argparse.Namespace) -> int:
    # Compile and benchmark a model using an allowlisted strategy and backend.
    record = compile_and_benchmark(
        Path(args.model),
        backend_name=args.backend,
        strategy_name=args.strategy,
        warmup=args.warmup,
        iters=args.iters,
        results_dir=Path(args.results) if args.results else None,
        model_kind=args.kind,
    )
    _print(record)
    return 0 if record["compile"]["ok"] or record.get("skip") else 1


def cmd_baseline(args: argparse.Namespace) -> int:
    # Run the standard baseline suite on CPU and optional TensorRT/YOLOv8n.
    results = Path(args.results)
    fixture = Path(args.fixture)
    if not fixture.exists():
        write_tiny_cnn(fixture)

    records = []
    records.append(
        compile_and_benchmark(
            fixture,
            backend_name="ort_cpu",
            strategy_name="baseline",
            warmup=args.warmup,
            iters=args.iters,
            results_dir=results,
            model_kind="fixture",
        )
    )

    trt = get_backend("tensorrt")
    ok, reason = trt.available()
    if ok:
        records.append(
            compile_and_benchmark(
                fixture,
                backend_name="tensorrt",
                strategy_name="baseline",
                warmup=args.warmup,
                iters=args.iters,
                results_dir=results,
                model_kind="fixture",
            )
        )
    else:
        skip_record = {
            "schema_version": 1,
            "run_id": str(uuid.uuid4()),
            "created_at": utc_now_iso(),
            "backend": "tensorrt",
            "model": {"path": str(fixture), "kind": "fixture"},
            "compile": {"ok": False, "ms": None, "error": None},
            "benchmark": None,
            "skip": {"backend": "tensorrt", "reason": reason},
        }
        write_run_json(results / "runs" / f"{skip_record['run_id']}.json", skip_record)
        append_history(results / "history.jsonl", skip_record)
        records.append(skip_record)

    yolo = Path(args.yolo) if args.yolo else REPO_ROOT / "experiments" / "models" / "yolov8n.onnx"
    if yolo.exists():
        records.append(
            compile_and_benchmark(
                yolo,
                backend_name="ort_cpu",
                strategy_name="ort_extended",
                warmup=max(3, args.warmup // 2),
                iters=max(5, args.iters // 2),
                results_dir=results,
                model_kind="yolov8n",
            )
        )
    else:
        records.append(
            {
                "backend": "ort_cpu",
                "model": {"path": str(yolo), "kind": "yolov8n"},
                "skip": {
                    "backend": "ort_cpu",
                    "reason": f"YOLOv8n ONNX not present at {yolo}; run scripts/export_yolov8n.py",
                },
            }
        )

    host = probe_host()
    summary = {
        "host": host,
        "runs": records,
        "flatten_k": flatten_features(),
    }
    out = results / "baseline_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    _print({"wrote": str(out), "run_count": len(records)})
    ort_ok = any(r.get("backend") == "ort_cpu" and r.get("compile", {}).get("ok") for r in records)
    return 0 if ort_ok else 1


def cmd_probe(args: argparse.Namespace) -> int:
    # Probe and print host platform, GPU, ROS 2, Gazebo, and PX4 status.
    _print(probe_host())
    return 0


def cmd_eval_baselines(args: argparse.Namespace) -> int:
    # Run the RQ2 Oracle and search baselines on a target ONNX model.
    from compiler.evaluation.baselines import run_oracle_and_baselines
    from compiler.llm.llm_client import build_client

    llm_client = build_client() if args.with_llm else None
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else [0]
    report = run_oracle_and_baselines(
        Path(args.model),
        budget_evals=args.budget,
        warmup=args.warmup,
        iters=args.iters,
        repeats=args.repeats,
        metric=args.metric,
        seeds=seeds,
        include_int8_static=args.include_int8_static,
        llm_client=llm_client,
        llm_rounds=args.llm_rounds,
        remeasure_repeats=args.remeasure_repeats,
        out_json=Path(args.out) if args.out else None,
    )
    _print({k: v for k, v in report.items() if k != "sweep"})
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    # Check or regenerate schemas/llm-proposal.schema.json from compiler/strategies.py.
    from compiler.schema_validate import LLM_PROPOSAL_SCHEMA_PATH, check_schema_consistency
    from compiler.strategies import proposal_json_schema

    if args.write:
        LLM_PROPOSAL_SCHEMA_PATH.write_text(
            json.dumps(proposal_json_schema(), indent=2) + "\n",
            encoding="utf-8",
        )
        _print({"wrote": str(LLM_PROPOSAL_SCHEMA_PATH)})
        return 0
    check_schema_consistency()
    _print({"ok": True, "schema": str(LLM_PROPOSAL_SCHEMA_PATH)})
    return 0


def cmd_export_deployment(args: argparse.Namespace) -> int:
    # Freeze a tuned strategy config into a deployable ONNX + manifest for on-board nodes.
    from compiler.deploy import export_deployment, strategy_from_result

    entry = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.key:
        for part in args.key.split("."):
            entry = entry[part]
    strategy = strategy_from_result(entry)
    manifest_path = export_deployment(
        Path(args.model),
        strategy,
        Path(args.out),
        provenance={"source_file": args.config, "key": args.key},
    )
    _print({"manifest": str(manifest_path)})
    return 0


def cmd_device_check(args: argparse.Namespace) -> int:
    # Readiness check: providers, precisions, Jetson power mode, telemetry, and test builds.
    import time as _time

    from compiler.strategies import (
        available_execution_providers,
        available_precisions,
        search_space,
        strategy_from_config,
    )
    from compiler.telemetry import TelemetrySampler, host_load_snapshot
    from nnc.probe import probe_host_light

    model = Path(args.model) if args.model else DEFAULT_FIXTURE
    if not model.is_file():
        write_tiny_cnn(model)

    with TelemetrySampler(interval_s=0.1) as sampler:
        _time.sleep(0.25)

    avail_eps = available_execution_providers()
    builds: dict[str, dict[str, object]] = {}
    for ep in avail_eps:
        cfg = {
            "execution_provider": ep,
            "graph_optimization_level": "extended",
            "precision": "fp32",
            "execution_mode": "sequential",
            "intra_op_num_threads": 1,
            "inter_op_num_threads": 1,
            "enable_mem_pattern": True,
        }
        rec = compile_and_benchmark(
            model,
            strategy_obj=strategy_from_config("ort_extended", cfg),
            warmup=2,
            iters=10,
            results_dir=None,
            telemetry="off",
        )
        builds[ep] = {
            "ok": rec["compile"]["ok"],
            "providers": rec["compile"].get("providers"),
            "error": rec["compile"].get("error"),
            "p95_ms": ((rec.get("benchmark") or {}).get("latency_ms") or {}).get("p95"),
            "min_cosine": (rec.get("fidelity") or {}).get("min_cosine_similarity"),
        }

    report = {
        "host": probe_host_light(),
        "providers_available": list(avail_eps),
        "precisions_by_provider": {ep: list(available_precisions(ep)) for ep in avail_eps},
        "search_space": {k: list(v) for k, v in search_space().items()},
        "host_load": host_load_snapshot(),
        "telemetry_probe": sampler.summary(),
        "builds": builds,
    }
    _print(report)
    return 0 if all(b["ok"] for b in builds.values()) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nnc", description="LLM-guided neural compiler")
    sub = parser.add_subparsers(dest="cmd", required=True)

    emit = sub.add_parser("emit-fixture", help="Write the tiny CNN ONNX fixture")
    emit.add_argument("--out", default=str(DEFAULT_FIXTURE))
    emit.add_argument("--gemm-k", type=int, default=None, help="Override Gemm K (default: Flatten width 64)")
    emit.add_argument("--broken", action="store_true", help="Allow Gemm K != Flatten width (regression case)")
    emit.set_defaults(func=cmd_emit_fixture)

    analyze = sub.add_parser("analyze", help="Print a graph summary")
    analyze.add_argument("model")
    analyze.set_defaults(func=cmd_analyze)

    rec = sub.add_parser("recommend", help="Allowlisted strategy recommendation")
    rec.add_argument("model")
    rec.add_argument("--strategy", default=None, help="Override (must be allowlisted)")
    rec.add_argument("--show-prompt", action="store_true")
    rec.set_defaults(func=cmd_recommend)

    infer = sub.add_parser("infer", help="Load an ORT CPU artifact and measure real latency")
    infer.add_argument("model")
    infer.add_argument("--graph-opt", default="extended", choices=("disable", "basic", "extended", "all"))
    infer.add_argument("--warmup", type=int, default=1)
    infer.add_argument("--iters", type=int, default=3)
    infer.set_defaults(func=cmd_infer)

    compile_p = sub.add_parser("compile", help="Compile and benchmark")
    compile_p.add_argument("model")
    compile_p.add_argument("--backend", choices=("ort_cpu", "ort", "tensorrt"), default="ort_cpu")
    compile_p.add_argument("--strategy", default="baseline", choices=ALLOWED_STRATEGY_NAMES)
    compile_p.add_argument("--warmup", type=int, default=10)
    compile_p.add_argument("--iters", type=int, default=50)
    compile_p.add_argument("--results", default=str(DEFAULT_RESULTS))
    compile_p.add_argument("--kind", default="onnx")
    compile_p.set_defaults(func=cmd_compile)

    baseline = sub.add_parser("baseline", help="ORT CPU baseline JSON; TensorRT skipped unless NVIDIA exists")
    baseline.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    baseline.add_argument("--results", default=str(DEFAULT_RESULTS))
    baseline.add_argument("--yolo", default="")
    baseline.add_argument("--warmup", type=int, default=10)
    baseline.add_argument("--iters", type=int, default=50)
    baseline.set_defaults(func=cmd_baseline)

    probe = sub.add_parser("probe", help="Print host/PX4/ROS/Gazebo/NVIDIA facts")
    probe.set_defaults(func=cmd_probe)

    eb = sub.add_parser("eval-baselines", help="Run RQ2 Oracle vs. Baselines (and optional LLM)")
    eb.add_argument("model")
    eb.add_argument("--budget", type=int, default=12)
    eb.add_argument("--warmup", type=int, default=5)
    eb.add_argument("--iters", type=int, default=20)
    eb.add_argument("--repeats", type=int, default=1)
    eb.add_argument("--metric", default="p95", choices=("mean", "p50", "p95", "p99"))
    eb.add_argument("--seeds", default="0")
    eb.add_argument("--include-int8-static", action="store_true")
    eb.add_argument("--with-llm", action="store_true")
    eb.add_argument("--llm-rounds", type=int, default=3)
    eb.add_argument("--remeasure-repeats", type=int, default=1)
    eb.add_argument("--out", default="")
    eb.set_defaults(func=cmd_eval_baselines)

    sch = sub.add_parser("schema", help="Validate or regenerate schemas/llm-proposal.schema.json")
    sch.add_argument("--write", action="store_true", help="Write schema JSON from compiler/strategies.py")
    sch.set_defaults(func=cmd_schema)

    exp = sub.add_parser("export-deployment", help="Export tuned deployment ONNX and JSON manifest")
    exp.add_argument("--model", required=True)
    exp.add_argument("--config", required=True, help="JSON result file with strategy/config")
    exp.add_argument("--key", default="", help="Optional dot path inside --config JSON")
    exp.add_argument("--out", required=True, help="Output directory for .deploy.onnx/.deploy.json")
    exp.set_defaults(func=cmd_export_deployment)

    dev = sub.add_parser("device-check", help="Check target host providers, telemetry, and test builds")
    dev.add_argument("--model", default="")
    dev.set_defaults(func=cmd_device_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except UnknownStrategyError as exc:
        print(exc, file=sys.stderr)
        return 2
    except SchemaError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
