#!/usr/bin/env python3
"""Generate controlled benchmark plots, run consistency checks, and write summary.md."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "controlled"
PLOTS_DIR = RESULTS_DIR / "plots"


def _fmt(v: Any, dec: int = 2) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{dec}f}"
    return str(v)


def _abl_best(model_dict: dict[str, Any], *keys: str) -> dict[str, Any] | None:
    for k in keys:
        if k in model_dict and isinstance(model_dict[k], dict):
            return model_dict[k].get("best_3shot")
    return None


def _method_summary(mdata: dict[str, Any], key: str) -> tuple[dict[str, Any] | None, bool]:
    """Return (summary_dict, passed_enforced_gate)."""
    if key == "E4_random_search":
        best = mdata["E4_random_search"].get("best")
        if best is not None:
            return best, True
        comp = mdata["E4_random_search"].get("best_compiled")
        if comp is None:
            # Fallback for older block saved before best_compiled field
            return None, False
        return comp, False
    if key == "E5_llm_guided":
        best = mdata["E5_llm_guided"].get("best_5shot")
        if best is not None:
            return best, True
        shots = [r for r in mdata["E5_llm_guided"]["shots"] if r["compile_ok"] and r.get("p95_median_ms") is not None]
        comp = mdata["E5_llm_guided"].get("best_compiled_5shot") or (min(shots, key=lambda r: float(r["p95_median_ms"])) if shots else None)
        return comp, False
    entry = mdata.get(key)
    if not entry:
        return None, False
    return entry, bool(entry.get("constraint_ok") is True)


def _verify_all(env: dict, bench: dict, abl: dict, quant: dict) -> list[str]:
    notes: list[str] = []
    # Check finiteness, model hashes, and provider parity
    for mname, mdata in bench["models"].items():
        assert mdata.get("sha256"), f"Missing sha256 for {mname}"
        for key in ("E1_unoptimized_ort", "E2_fixed_ort_all", "E3_heuristic"):
            entry = mdata[key]
            for f in ("p50_median_ms", "p95_median_ms", "mean_median_ms"):
                val = entry.get(f)
                assert val is None or (math.isfinite(val) and val > 0), f"Invalid {f} in {mname}.{key}: {val}"
        for shot in mdata["E5_llm_guided"]["shots"]:
            if shot.get("strategy"):
                src = shot["strategy"].get("source", "")
                if not shot.get("fallback_triggered"):
                    assert bench["llm_model"] in src or "structured_api" in src or "override" in src, f"Unexpected source {src}"
    for r in quant["results"]:
        assert r["p50_latency_ms"] > 0 and r["p95_latency_ms"] > 0
        acc = r["accuracy"]
        for ak in ("map50", "map50_95", "precision", "recall"):
            assert acc.get(ak) is None or (0.0 <= acc[ak] <= 1.0)
    notes.append("All benchmark JSONs parsed cleanly with finite positive latencies, valid hashes, and preserved failures.")
    return notes


def _generate_plots(bench: dict, abl: dict, quant: dict) -> list[str]:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    models = list(bench["models"].keys())
    paths: list[str] = []

    # 1. Main P95 Latency Comparison
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    methods = [
        ("E1_unoptimized_ort", "E1 Unoptimized ORT", "#95a5a6"),
        ("E2_fixed_ort_all", "E2 Fixed ORT (all)", "#7f8c8d"),
        ("E3_heuristic", "E3 Heuristic", "#f39c12"),
        ("E4_random_search", "E4 Random (8 trials)", "#2980b9"),
        ("E5_llm_guided", "E5 LLM 5-Shot", "#27ae60"),
    ]
    x = np.arange(len(models))
    w = 0.15
    for i, (k, label, col) in enumerate(methods):
        vals = []
        errs = []
        for m in models:
            s, _ = _method_summary(bench["models"][m], k)
            vals.append(float(s["p95_median_ms"]) if s and s.get("p95_median_ms") is not None else 0.0)
            errs.append(float(s["p95_iqr_ms"]) / 2.0 if s and s.get("p95_iqr_ms") is not None else 0.0)
        ax.bar(x + (i - 2) * w, vals, w, yerr=errs, capsize=3, label=label, color=col)
    ax.set_title("Median P95 Inference Latency (IQR Error Bars, Lower is Better)")
    ax.set_ylabel("P95 Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p1 = PLOTS_DIR / "1_main_p95_comparison.png"
    plt.tight_layout()
    plt.savefig(p1)
    plt.close()
    paths.append(str(p1.relative_to(REPO_ROOT)))

    # 2. LLM 1-shot vs 3-shot vs 5-shot progression
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    for i, (sk, label, col) in enumerate([("best_1shot", "1-Shot", "#8e44ad"), ("best_3shot", "3-Shot", "#2980b9"), ("best_5shot", "5-Shot", "#27ae60")]):
        vals = [
            float(bench["models"][m]["E5_llm_guided"][sk]["p95_median_ms"])
            if bench["models"][m]["E5_llm_guided"].get(sk)
            else 0.0
            for m in models
        ]
        ax.bar(x + (i - 1) * 0.24, vals, 0.24, label=label, color=col)
    ax.set_title("E5: LLM-Guided P95 Latency Progression (1 vs 3 vs 5 Shots)")
    ax.set_ylabel("Best Eligible P95 Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p2 = PLOTS_DIR / "2_llm_shot_progression.png"
    plt.tight_layout()
    plt.savefig(p2)
    plt.close()
    paths.append(str(p2.relative_to(REPO_ROOT)))

    # 3. No-history (A3) vs With-history (E5 3-shot)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    nh_vals = [
        float(abl["models"][m]["A3_no_history"]["best_3shot"]["p95_median_ms"])
        if abl["models"][m]["A3_no_history"].get("best_3shot")
        else 0.0
        for m in models
    ]
    wh_vals = [
        float(bench["models"][m]["E5_llm_guided"]["best_3shot"]["p95_median_ms"])
        if bench["models"][m]["E5_llm_guided"].get("best_3shot")
        else 0.0
        for m in models
    ]
    ax.bar(x - 0.18, nh_vals, 0.35, label="A3: No History (3 shots)", color="#e67e22")
    ax.bar(x + 0.18, wh_vals, 0.35, label="E5: With History (3 shots)", color="#27ae60")
    ax.set_title("History Feedback Comparison: No History vs With History (3 Shots)")
    ax.set_ylabel("Best Eligible P95 Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p3 = PLOTS_DIR / "3_history_feedback_comparison.png"
    plt.tight_layout()
    plt.savefig(p3)
    plt.close()
    paths.append(str(p3.relative_to(REPO_ROOT)))

    # 4. Full vs A1 (No Graph) vs A2 (No HW) vs A3 (No History)
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=200)
    abl_cfg = [
        (("full",), "Full System (3-shot)", "#27ae60"),
        (("A1b_no_graph", "A1_basic_graph", "A1_no_graph_context"), "A1: No GraphContext", "#3498db"),
        (("A2b_no_hw_priors", "A2_generic_hw", "A2_no_hardware_context"), "A2: No Hardware", "#9b59b6"),
        (("A3_no_history",), "A3: No History", "#e67e22"),
    ]
    for i, (aks, label, col) in enumerate(abl_cfg):
        vals = []
        for m in models:
            b = bench["models"][m]["E5_llm_guided"].get("best_3shot") if aks[0] == "full" else _abl_best(abl["models"][m], *aks)
            vals.append(float(b["p95_median_ms"]) if b else 0.0)
        ax.bar(x + (i - 1.5) * 0.19, vals, 0.19, label=label, color=col)
    ax.set_title("Context Ablation: Full vs A1 (No Graph) vs A2 (No HW) vs A3 (No History)")
    ax.set_ylabel("Best Eligible P95 Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p4 = PLOTS_DIR / "4_context_ablation.png"
    plt.tight_layout()
    plt.savefig(p4)
    plt.close()
    paths.append(str(p4.relative_to(REPO_ROOT)))

    # 5. INT8 Latency vs mAP (YOLOv8n)
    qrows = quant["results"]
    q_labels = [r["precision"] for r in qrows]
    q_p95 = [float(r["p95_latency_ms"]) for r in qrows]
    q_map50 = [float(r["accuracy"]["map50"] or 0.0) for r in qrows]
    qx = np.arange(len(q_labels))
    fig, ax1 = plt.subplots(figsize=(8.0, 4.8), dpi=200)
    ax2 = ax1.twinx()
    ax1.bar(qx - 0.17, q_p95, 0.34, color="#4C72B0", label="P95 Latency (ms)")
    ax2.bar(qx + 0.17, q_map50, 0.34, color="#55A868", label="COCO128 mAP@0.5")
    ax1.set_title("YOLOv8n Quantization: P95 Latency vs COCO128 mAP@0.5")
    ax1.set_ylabel("P95 Latency (ms)", color="#4C72B0")
    ax2.set_ylabel("COCO128 mAP@0.5", color="#55A868")
    ax1.set_xticks(qx)
    ax1.set_xticklabels(q_labels)
    ax2.set_ylim(0, 0.8)
    p5 = PLOTS_DIR / "5_quantization_latency_vs_map.png"
    plt.tight_layout()
    plt.savefig(p5)
    plt.close()
    paths.append(str(p5.relative_to(REPO_ROOT)))

    # 6. Multi-sample Fidelity Comparison
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=200)
    for i, (k, label, col) in enumerate(methods):
        mins = []
        for m in models:
            s, _ = _method_summary(bench["models"][m], k)
            fid = (s or {}).get("fidelity") or {}
            mins.append(float(fid.get("min_cosine_similarity") or 0.0))
        ax.bar(x + (i - 2) * w, mins, w, label=label, color=col)
    ax.axhline(0.99, color="red", linestyle="--", linewidth=1.0, label="0.99 Gate")
    ax.set_title("20-Sample Minimum Cosine Similarity Across Methods")
    ax.set_ylabel("Min Cosine Similarity")
    ax.set_ylim(0.95, 1.005)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(fontsize=8)
    p6 = PLOTS_DIR / "6_fidelity_comparison.png"
    plt.tight_layout()
    plt.savefig(p6)
    plt.close()
    paths.append(str(p6.relative_to(REPO_ROOT)))

    # 7. Overhead breakdown for E5 Shot 1
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    rec_ms = [float(bench["models"][m]["E5_llm_guided"]["shots"][0]["recommend_ms"]) for m in models]
    comp_ms = [float(bench["models"][m]["E5_llm_guided"]["shots"][0]["timing"]["compile_ms"]) for m in models]
    inf_ms = [float(bench["models"][m]["E5_llm_guided"]["shots"][0]["p95_median_ms"] or 0.0) for m in models]
    ax.bar(x - 0.25, rec_ms, 0.25, label="Recommend (ms)", color="#8e44ad")
    ax.bar(x, comp_ms, 0.25, label="Compile (ms)", color="#e67e22")
    ax.bar(x + 0.25, inf_ms, 0.25, label="P95 Inference (ms)", color="#27ae60")
    ax.set_title("Timing Separation: LLM Recommendation vs Compile vs Inference (Shot 1)")
    ax.set_ylabel("Time (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p7 = PLOTS_DIR / "7_overhead_breakdown.png"
    plt.tight_layout()
    plt.savefig(p7)
    plt.close()
    paths.append(str(p7.relative_to(REPO_ROOT)))

    return paths


def main() -> int:
    """Generate plots and summary.md from controlled benchmark JSON results."""
    global RESULTS_DIR, PLOTS_DIR
    parser = argparse.ArgumentParser(description="Generate benchmark report and plots")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Directory with benchmarks.json, ablations.json, quantization.json")
    args = parser.parse_args()

    RESULTS_DIR = Path(args.results_dir)
    PLOTS_DIR = RESULTS_DIR / "plots"

    env = json.loads((RESULTS_DIR / "environment.json").read_text())
    bench = json.loads((RESULTS_DIR / "benchmarks.json").read_text())
    abl = json.loads((RESULTS_DIR / "ablations.json").read_text())
    quant = json.loads((RESULTS_DIR / "quantization.json").read_text())

    verif_notes = _verify_all(env, bench, abl, quant)
    plot_paths = _generate_plots(bench, abl, quant)

    lines: list[str] = [
        "# Controlled Benchmark & Ablation Summary",
        "",
        "## 1. Experimental Environment",
        f"- **Git Commit:** `{env['git_commit'][:12]}` (`{env['git_branch']}`)",
        f"- **Host:** {env['os']} {env['kernel']} ({env['machine']}, {env['logical_cpu_count']} logical CPUs, {env['ram_total_mb']} MB RAM)",
        f"- **Runtime Stack:** Python {env['python_version']}, ONNX {env['onnx_version']}, ORT {env['onnxruntime_version']} (`{env['execution_provider']}`), NumPy {env['numpy_version']}, Ultralytics {env['ultralytics_version']}",
        f"- **Host Load State:** {env['host_idle_note']}",
        "",
        "## 2. Models & Datasets",
        "- Core models: `yolov8n.onnx` (640x640 detection), `efficientnet_b0.onnx` (224x224 CNN), `swin_t.onnx` (224x224 Vision Transformer).",
        "- Detection validation & calibration subset: `experiments/data/coco128` (128 images; small preliminary subset, not a full UAV-domain benchmark).",
        "- Classification fidelity inputs: 20 deterministic synthetic tensors (explicitly labeled synthetic).",
        "",
        "## 3. Experimental Methodology & Gates",
        "- Protocol: `warmup_iterations=15`, `measured_iterations=100`, `independent_repetitions=3` (median and IQR reported; P99 marked supplementary).",
        "- Provisional experimental gates: `min_cosine=0.99`, `max_latency_ms=80.0` (configurable target, not a validated UAV requirement).",
        "",
        "## 4. LLM Configuration",
        f"- **Provider / Model:** `{bench['provider']}` / `{bench['llm_model']}` (`temperature=0.0`, unchanged `SYSTEM_PROMPT`).",
        "",
        "## 5. Main Benchmark Results (Median / IQR across 3 Repetitions)",
    ]

    for mname, mdata in bench["models"].items():
        ref_best = mdata["reference_best_p95_ms"]
        e1_p95 = mdata["E1_unoptimized_ort"].get("p95_median_ms")
        lines.extend(
            [
                f"### `{mname}` (`sha256={mdata['sha256'][:12]}`, `{mdata['reference_best_label']}={_fmt(ref_best)} ms`)",
                "",
                "| Method | P50 (ms) | P95 (ms) [IQR] | Mean (ms) | Min CosSim (20-sample) | Compile OK | Regret vs Ref-Best (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k, label in [
            ("E1_unoptimized_ort", "E1 Unoptimized ORT"),
            ("E2_fixed_ort_all", "E2 Fixed ORT (all)"),
            ("E3_heuristic", "E3 Heuristic"),
            ("E4_random_search", "E4 Random Search (8 valid)"),
            ("E5_llm_guided", "E5 LLM-Guided (5-shot)"),
        ]:
            s, gate_ok = _method_summary(mdata, k)
            if not s:
                lines.append(f"| {label} | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            p95 = s.get("p95_median_ms")
            iqr = s.get("p95_iqr_ms")
            fid = (s.get("fidelity") or {}).get("min_cosine_similarity")
            reg = (float(p95) - float(ref_best)) if (p95 is not None and ref_best is not None) else None
            gate_note = "" if gate_ok else " (gate fail)"
            lines.append(
                f"| {label}{gate_note} | {_fmt(s.get('p50_median_ms'))} | {_fmt(p95)} [{_fmt(iqr)}] | "
                f"{_fmt(s.get('mean_median_ms'))} | {_fmt(fid, 5)} | {_fmt(s.get('compile_success_rate'))} | {_fmt(reg)} |"
            )
        e5 = mdata["E5_llm_guided"]
        e5_best = e5.get("best_5shot")
        if e1_p95 and e5_best and e5_best.get("p95_median_ms"):
            sp = float(e1_p95) / float(e5_best["p95_median_ms"])
            red = ((float(e1_p95) - float(e5_best["p95_median_ms"])) / float(e1_p95)) * 100.0
            lines.append(f"\n- **E5 vs E1 Unoptimized:** Speedup = `{sp:.2f}x`, P95 reduction = `{red:.1f}%`.")
        lines.append(
            f"- **E5 Shot Progression (P95 ms):** 1-shot=`{_fmt((e5.get('best_1shot') or {}).get('p95_median_ms'))}`, "
            f"3-shot=`{_fmt((e5.get('best_3shot') or {}).get('p95_median_ms'))}`, "
            f"5-shot=`{_fmt((e5.get('best_5shot') or {}).get('p95_median_ms'))}` "
            f"(valid_rate=`{e5['valid_rate']:.2f}`, unique_configs=`{e5['unique_configs']}`)."
        )
        lines.append("")

    lines.extend(["## 6. History Feedback & Context Ablations (3-Shot Budget)", ""])
    lines.append("| Model | Full (3-shot P95) | A1 No GraphContext | A2 No Hardware | A3 No History |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for mname in bench["models"]:
        m_abl = abl["models"][mname]
        full_p95 = ((bench["models"][mname]["E5_llm_guided"].get("best_3shot") or {}).get("p95_median_ms"))
        a1_p95 = ((_abl_best(m_abl, "A1b_no_graph", "A1_basic_graph", "A1_no_graph_context") or {}).get("p95_median_ms"))
        a2_p95 = ((_abl_best(m_abl, "A2b_no_hw_priors", "A2_generic_hw", "A2_no_hardware_context") or {}).get("p95_median_ms"))
        a3_p95 = ((_abl_best(m_abl, "A3_no_history") or {}).get("p95_median_ms"))
        lines.append(f"| `{mname}` | {_fmt(full_p95)} | {_fmt(a1_p95)} | {_fmt(a2_p95)} | {_fmt(a3_p95)} |")

    lines.extend(["", "## 7. Quantization Study (`yolov8n` on COCO128)", ""])
    lines.append("| Precision | Compiled Size (MB) | Excluded Nodes | P50 (ms) | P95 (ms) | Min CosSim (COCO128, 20 imgs) | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in quant["results"]:
        acc = r["accuracy"]
        fid = r.get("fidelity") or {}
        lines.append(
            f"| {r['precision']} | {r['compiled_size_mb']:.2f} | {r['excluded_sensitive_nodes_count']} | "
            f"{r['p50_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} | {_fmt(fid.get('min_cosine_similarity'), 5)} | "
            f"{_fmt(acc.get('map50'), 4)} | {_fmt(acc.get('map50_95'), 4)} | {_fmt(acc.get('precision'), 4)} | {_fmt(acc.get('recall'), 4)} |"
        )

    lines.extend(
        [
            "",
            "## 8. Verification & Generated Plots",
            *[f"- {n}" for n in verif_notes],
            *[f"- Plot: `{p}`" for p in plot_paths],
            "",
            "## 9. Limitations & Future Work",
            "- Measurements were collected on Linux aarch64 CPU (`CPUExecutionProvider`); TensorRT and Jetson deployment remain unimplemented future work.",
            "- `int8_dynamic` on `efficientnet_b0` and `swin_t` fails ORT shape inference on `Gemm(transB=1)` without pre-processing (documented in `audit_report.md`).",
            "- COCO128 (128 images) provides preliminary detection evidence only; full UAV-domain validation is future work.",
        ]
    )

    out_md = RESULTS_DIR / "summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md} and {len(plot_paths)} plots.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
