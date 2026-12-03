# Controlled Benchmark & Ablation Summary

## 1. Experimental Environment
- **Git Commit:** `cbcd9bf70d8c` (`main`)
- **Host:** Linux 7.0.0-44-generic (aarch64, 6 logical CPUs, 9910.6 MB RAM)
- **Runtime Stack:** Python 3.12.3, ONNX 1.23.2, ORT 1.30.0 (`CPUExecutionProvider`), NumPy 2.5.3, Ultralytics 8.4.218
- **Host Load State:** No PX4/Gazebo/ROS2 simulation processes running at capture time

## 2. Models & Datasets
- Core models: `yolov8n.onnx` (640x640 detection), `efficientnet_b0.onnx` (224x224 CNN), `swin_t.onnx` (224x224 Vision Transformer).
- Detection validation & calibration subset: `experiments/data/coco128` (128 images; small preliminary subset, not a full UAV-domain benchmark).
- Classification fidelity inputs: 20 deterministic synthetic tensors (explicitly labeled synthetic).

## 3. Experimental Methodology & Gates
- Protocol: `warmup_iterations=15`, `measured_iterations=100`, `independent_repetitions=3` (median and IQR reported; P99 marked supplementary).
- Provisional experimental gates: `min_cosine=0.99`, `max_latency_ms=80.0` (configurable target, not a validated UAV requirement).

## 4. LLM Configuration
- **Provider / Model:** `gemini` / `gemini-flash-lite-latest` (`temperature=0.0`, unchanged `SYSTEM_PROMPT`).

## 5. Main Benchmark Results (Median / IQR across 3 Repetitions)
### `yolov8n` (`sha256=d380914ece9e`, `best_observed_across_matched_block=57.17 ms`)

| Method | P50 (ms) | P95 (ms) [IQR] | Mean (ms) | Min CosSim (20-sample) | Compile OK | Regret vs Ref-Best (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| E1 Unoptimized ORT | 45.62 | 59.59 [5.29] | 47.96 | 1.00000 | 1.00 | 2.42 |
| E2 Fixed ORT (all) | 45.65 | 57.17 [2.07] | 47.22 | 1.00000 | 1.00 | 0.00 |
| E3 Heuristic | 62.66 | 71.70 [3.89] | 64.68 | 1.00000 | 1.00 | 14.53 |
| E4 Random Search (8 valid) | 57.92 | 66.19 [9.59] | 58.91 | 1.00000 | 1.00 | 9.03 |
| E5 LLM-Guided (5-shot) | 62.68 | 71.63 [1.80] | 63.81 | 1.00000 | 1.00 | 14.47 |

- **E5 vs E1 Unoptimized:** Speedup = `0.83x`, P95 reduction = `-20.2%`.
- **E5 Shot Progression (P95 ms):** 1-shot=`77.75`, 3-shot=`71.63`, 5-shot=`71.63` (valid_rate=`1.00`, unique_configs=`5`).

### `efficientnet_b0` (`sha256=02f4a27d6812`, `best_observed_across_matched_block=12.00 ms`)

| Method | P50 (ms) | P95 (ms) [IQR] | Mean (ms) | Min CosSim (20-sample) | Compile OK | Regret vs Ref-Best (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| E1 Unoptimized ORT | 12.14 | 15.47 [1.66] | 12.88 | 1.00000 | 1.00 | 3.47 |
| E2 Fixed ORT (all) | 11.25 | 12.98 [0.60] | 11.68 | 1.00000 | 1.00 | 0.98 |
| E3 Heuristic | 13.87 | 17.06 [1.55] | 14.58 | 1.00000 | 1.00 | 5.06 |
| E4 Random Search (8 valid) | 10.56 | 12.61 [0.60] | 10.76 | 0.99819 | 1.00 | 0.61 |
| E5 LLM-Guided (5-shot) | 10.02 | 12.00 [2.73] | 10.10 | 1.00000 | 1.00 | 0.00 |

- **E5 vs E1 Unoptimized:** Speedup = `1.29x`, P95 reduction = `22.4%`.
- **E5 Shot Progression (P95 ms):** 1-shot=`12.59`, 3-shot=`12.42`, 5-shot=`12.00` (valid_rate=`1.00`, unique_configs=`5`).

### `swin_t` (`sha256=674dca1387f9`, `best_observed_across_matched_block=40.36 ms`)

| Method | P50 (ms) | P95 (ms) [IQR] | Mean (ms) | Min CosSim (20-sample) | Compile OK | Regret vs Ref-Best (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| E1 Unoptimized ORT (gate fail) | 73.00 | 90.15 [8.70] | 76.04 | 1.00000 | 1.00 | 49.79 |
| E2 Fixed ORT (all) (gate fail) | 69.04 | 86.53 [1.96] | 71.15 | 1.00000 | 1.00 | 46.17 |
| E3 Heuristic (gate fail) | 79.80 | 91.46 [1.25] | 81.00 | 1.00000 | 1.00 | 51.10 |
| E4 Random Search (8 valid) | 36.38 | 40.36 [2.92] | 36.20 | 0.99956 | 1.00 | 0.00 |
| E5 LLM-Guided (5-shot) | 35.07 | 40.45 [0.93] | 34.70 | 0.99956 | 1.00 | 0.09 |

- **E5 vs E1 Unoptimized:** Speedup = `2.23x`, P95 reduction = `55.1%`.
- **E5 Shot Progression (P95 ms):** 1-shot=`49.92`, 3-shot=`40.45`, 5-shot=`40.45` (valid_rate=`0.60`, unique_configs=`4`).

## 6. History Feedback & Context Ablations (3-Shot Budget)

| Model | Full (3-shot P95) | A1 No GraphContext | A2 No Hardware | A3 No History |
| :--- | :---: | :---: | :---: | :---: |
| `yolov8n` | 71.63 | 70.07 | 71.40 | 73.31 |
| `efficientnet_b0` | 12.42 | 13.20 | 12.92 | 12.32 |
| `swin_t` | 40.45 | 40.73 | 74.38 | 47.36 |

## 7. Quantization Study (`yolov8n` on COCO128)

| Precision | Compiled Size (MB) | Excluded Nodes | P50 (ms) | P95 (ms) | Min CosSim (COCO128, 20 imgs) | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| fp32 | 12.23 | 0 | 65.85 | 86.46 | 1.00000 | 0.6057 | 0.4514 | 0.6891 | 0.5096 |
| int8_dynamic | 12.25 | 65 | 65.75 | 80.78 | 0.99999 | 0.6058 | 0.4475 | 0.6910 | 0.5102 |
| int8_static | 3.45 | 65 | 48.91 | 81.20 | 0.99805 | 0.5666 | 0.4000 | 0.6079 | 0.5254 |

## 8. Verification & Generated Plots
- All benchmark JSONs parsed cleanly with finite positive latencies, valid hashes, and preserved failures.
- Plot: `experiments/results/controlled/plots/1_main_p95_comparison.png`
- Plot: `experiments/results/controlled/plots/2_llm_shot_progression.png`
- Plot: `experiments/results/controlled/plots/3_history_feedback_comparison.png`
- Plot: `experiments/results/controlled/plots/4_context_ablation.png`
- Plot: `experiments/results/controlled/plots/5_quantization_latency_vs_map.png`
- Plot: `experiments/results/controlled/plots/6_fidelity_comparison.png`
- Plot: `experiments/results/controlled/plots/7_overhead_breakdown.png`

## 9. Limitations & Future Work
- Measurements were collected on Linux aarch64 CPU (`CPUExecutionProvider`); TensorRT and Jetson deployment remain unimplemented future work.
- `int8_dynamic` on `efficientnet_b0` and `swin_t` fails ORT shape inference on `Gemm(transB=1)` without pre-processing (documented in `audit_report.md`).
- COCO128 (128 images) provides preliminary detection evidence only; full UAV-domain validation is future work.
