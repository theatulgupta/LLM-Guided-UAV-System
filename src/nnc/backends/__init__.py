from __future__ import annotations

from nnc.backends.base import Backend, BackendRegistry, BackendSkip, CompiledModel, StrategySpec
from nnc.backends.ort_cpu import OrtBackend, OrtCpuBackend, ProviderFallbackError
from nnc.backends.tensorrt import TensorRtBackend

DEFAULT_BACKEND_REGISTRY = BackendRegistry()
DEFAULT_BACKEND_REGISTRY.register("ort_cpu", OrtCpuBackend)
DEFAULT_BACKEND_REGISTRY.register("ort", OrtCpuBackend)
DEFAULT_BACKEND_REGISTRY.register("tensorrt", TensorRtBackend)

__all__ = [
    "Backend",
    "BackendRegistry",
    "BackendSkip",
    "CompiledModel",
    "DEFAULT_BACKEND_REGISTRY",
    "OrtBackend",
    "OrtCpuBackend",
    "ProviderFallbackError",
    "StrategySpec",
    "TensorRtBackend",
]
