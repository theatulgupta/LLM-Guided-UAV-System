"""TensorRT backend. Compiles only when an NVIDIA GPU and TensorRT are present."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from nnc.backends.base import Backend, CompiledModel


def jetson_probe() -> tuple[bool, str]:
    """Detect NVIDIA Jetson SoC (where /dev/nvidia0 and nvidia-smi are typically absent)."""
    release = Path("/etc/nv_tegra_release")
    model_txt = ""
    for devtree in (Path("/proc/device-tree/model"), Path("/sys/firmware/devicetree/base/model")):
        try:
            if devtree.is_file():
                model_txt = devtree.read_text(encoding="utf-8", errors="ignore").strip("\x00 \n")
                break
        except OSError:
            continue
    nvhost = any(Path(dev).exists() for dev in ("/dev/nvhost-gpu", "/dev/nvhost-ctrl-gpu", "/dev/nvgpu"))
    if release.is_file() or "jetson" in model_txt.lower() or nvhost:
        return True, f"jetson model={model_txt or 'unknown'} nv_tegra_release={release.is_file()} nvhost={nvhost}"
    return False, "not a Jetson"


def nvidia_probe() -> tuple[bool, str]:
    """Return (present, evidence) for discrete or Jetson NVIDIA GPUs. Never invent a GPU."""
    is_jetson, jetson_evidence = jetson_probe()
    if is_jetson:
        return True, jetson_evidence
    smi = shutil.which("nvidia-smi")
    dev = Path("/dev/nvidia0")
    if smi is None and not dev.exists():
        return False, (
            "no NVIDIA device: nvidia-smi not on PATH, /dev/nvidia0 missing, and not a Jetson"
        )
    return True, f"nvidia-smi={smi} nvidia0={dev.exists()}"


class TensorRtBackend(Backend):
    name = "tensorrt"

    def available(self) -> tuple[bool, str | None]:
        present, evidence = nvidia_probe()
        if not present:
            return False, evidence
        try:
            import tensorrt  # noqa: F401
        except ImportError:
            return False, f"NVIDIA GPU present ({evidence}) but the tensorrt Python package is not installed"
        return True, None

    def compile(self, model_bytes: bytes, *, graph_opt: str) -> CompiledModel:
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(reason)
        raise RuntimeError("TensorRT compile path is not wired; GPU was present but no builder is configured")

    def infer(self, compiled: CompiledModel, feeds: dict[str, Any]) -> list[Any]:
        raise RuntimeError("TensorRT infer is unavailable on this host")
