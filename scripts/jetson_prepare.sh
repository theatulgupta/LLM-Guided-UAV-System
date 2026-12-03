#!/usr/bin/env bash
# Prepare an NVIDIA Jetson host for hardware-in-the-loop compiler runs and print diagnostics.
#   bash scripts/jetson_prepare.sh [POWER_MODE_ID]
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Board =="
cat /proc/device-tree/model 2>/dev/null | tr -d '\0' || true
echo
if [ -f /etc/nv_tegra_release ]; then
  head -1 /etc/nv_tegra_release
else
  echo "WARNING: /etc/nv_tegra_release missing (not a Jetson?)"
fi

echo "== Power mode =="
if command -v nvpmodel >/dev/null 2>&1; then
  if [ "${1:-}" != "" ]; then
    echo "Setting power mode $1 (sudo)"
    sudo nvpmodel -m "$1"
  fi
  nvpmodel -q || true
else
  echo "nvpmodel not found"
fi
echo "Tip: pin clocks (sudo jetson_clocks) or record DVFS state in run metadata."

echo "== Telemetry =="
if command -v tegrastats >/dev/null 2>&1; then
  echo "tegrastats: $(command -v tegrastats)"
else
  echo "WARNING: tegrastats not found; telemetry falls back to sysfs"
fi

echo "== onnxruntime providers =="
python3 - <<'PY'
import onnxruntime as ort
print("onnxruntime:", ort.__version__)
print("available:", ort.get_available_providers())
missing = [p for p in ("CUDAExecutionProvider", "TensorrtExecutionProvider") if p not in ort.get_available_providers()]
if missing:
    print("WARNING: missing", missing, "- install the Jetson onnxruntime-gpu wheel for JetPack")
PY

echo "== Repository device check (real builds on available providers) =="
python3 -m compiler device-check
echo
echo "Next:"
echo "  python3 scripts/run_benchmark_suite.py --config experiments/configs/jetson_orin.yaml --out-dir experiments/results/jetson"
