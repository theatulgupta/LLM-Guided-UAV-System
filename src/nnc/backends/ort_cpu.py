"""ONNX Runtime backend for allowlisted execution providers (CPU, XNNPACK, CUDA, TensorRT)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from nnc.backends.base import Backend, CompiledModel

# Allowlist names map to actual onnxruntime registration spellings (Xnnpack / Tensorrt).
_ORT_NAME: dict[str, str] = {
    "CPUExecutionProvider": "CPUExecutionProvider",
    "XNNPACKExecutionProvider": "XnnpackExecutionProvider",
    "CUDAExecutionProvider": "CUDAExecutionProvider",
    "TensorRTExecutionProvider": "TensorrtExecutionProvider",
}
_ALLOWLIST_NAME: dict[str, str] = {v: k for k, v in _ORT_NAME.items()}

SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(_ORT_NAME)
DEFAULT_TRT_CACHE = Path(os.environ.get("NNC_TRT_CACHE_DIR", "experiments/cache/trt"))

_OPT_LEVELS = {
    "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}

_EXEC_MODES = {
    "sequential": ort.ExecutionMode.ORT_SEQUENTIAL,
    "parallel": ort.ExecutionMode.ORT_PARALLEL,
}


class ProviderFallbackError(RuntimeError):
    """Raised when ORT silently falls back away from the requested primary provider."""


def to_ort_provider(name: str) -> str:
    """Translate an allowlist provider name into ORT's internal provider spelling."""
    return _ORT_NAME.get(name, name)


def from_ort_provider(name: str) -> str:
    """Translate ORT's internal provider spelling back into the canonical allowlist name."""
    return _ALLOWLIST_NAME.get(name, name)


def available_providers() -> list[str]:
    """Return available ORT execution providers normalized to canonical allowlist names."""
    return [from_ort_provider(p) for p in ort.get_available_providers()]


def _build_provider_chain(
    execution_provider: str,
    *,
    precision: str = "fp32",
    trt_cache_dir: Path | None = None,
    xnnpack_threads: int = 0,
) -> list[Any]:
    if execution_provider == "CPUExecutionProvider":
        return ["CPUExecutionProvider"]
    if execution_provider == "XNNPACKExecutionProvider":
        opts: dict[str, str] = {}
        if xnnpack_threads > 0:
            opts["intra_op_num_threads"] = str(int(xnnpack_threads))
        return [(to_ort_provider("XNNPACKExecutionProvider"), opts), "CPUExecutionProvider"]
    if execution_provider == "CUDAExecutionProvider":
        return [("CUDAExecutionProvider", {"device_id": "0"}), "CPUExecutionProvider"]
    if execution_provider == "TensorRTExecutionProvider":
        cache = Path(trt_cache_dir or DEFAULT_TRT_CACHE)
        cache.mkdir(parents=True, exist_ok=True)
        trt_opts: dict[str, Any] = {
            "device_id": "0",
            "trt_engine_cache_enable": "True",
            "trt_engine_cache_path": str(cache),
            "trt_fp16_enable": "True" if precision == "fp16" else "False",
            "trt_int8_enable": "False",
        }
        return [
            (to_ort_provider("TensorRTExecutionProvider"), trt_opts),
            ("CUDAExecutionProvider", {"device_id": "0"}),
            "CPUExecutionProvider",
        ]
    raise ValueError(f"OrtCpuBackend does not support execution_provider={execution_provider!r}")


class OrtCpuBackend(Backend):
    name = "ort_cpu"
    supports_fidelity_reference = True

    def compile_strategy(self, model_bytes: bytes, strategy: Any) -> CompiledModel:
        """Compile with full ORT strategy execution provider, precision, threads, and mem pattern."""
        return self.compile(
            model_bytes,
            graph_opt=strategy.ort_graph_opt,
            execution_provider=strategy.execution_provider,
            execution_mode=strategy.execution_mode,
            intra_op_num_threads=strategy.intra_op_num_threads,
            inter_op_num_threads=strategy.inter_op_num_threads,
            enable_mem_pattern=strategy.enable_mem_pattern,
            precision=getattr(strategy, "precision", "fp32"),
        )

    def available(self) -> tuple[bool, str | None]:
        if "CPUExecutionProvider" not in ort.get_available_providers():
            return False, "onnxruntime was built without CPUExecutionProvider"
        return True, None

    def compile(
        self,
        model_bytes: bytes,
        *,
        graph_opt: str,
        execution_provider: str = "CPUExecutionProvider",
        execution_mode: str = "sequential",
        intra_op_num_threads: int = 0,
        inter_op_num_threads: int = 0,
        enable_mem_pattern: bool = True,
        precision: str = "fp32",
        trt_cache_dir: Path | None = None,
        strict_provider: bool = True,
    ) -> CompiledModel:
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(reason)
        if graph_opt not in _OPT_LEVELS:
            raise ValueError(f"unknown ORT graph_opt {graph_opt!r}; allowed={sorted(_OPT_LEVELS)}")
        if execution_mode not in _EXEC_MODES:
            raise ValueError(f"unknown execution_mode {execution_mode!r}; allowed={sorted(_EXEC_MODES)}")

        if execution_provider not in _ORT_NAME:
            raise ValueError(f"OrtCpuBackend does not support execution_provider={execution_provider!r}")
        available_eps = set(available_providers())
        if execution_provider not in available_eps:
            raise RuntimeError(
                f"{execution_provider} not available in this onnxruntime build: {sorted(available_eps)}"
            )
        providers = _build_provider_chain(
            execution_provider,
            precision=precision,
            trt_cache_dir=trt_cache_dir,
            xnnpack_threads=intra_op_num_threads,
        )

        options = ort.SessionOptions()
        options.graph_optimization_level = _OPT_LEVELS[graph_opt]
        options.execution_mode = _EXEC_MODES[execution_mode]
        options.enable_mem_pattern = bool(enable_mem_pattern)
        if execution_provider == "XNNPACKExecutionProvider":
            # XNNPACK runs its own internal threadpool; avoid oversubscribing the CPU fallback pool.
            options.intra_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        elif intra_op_num_threads > 0:
            options.intra_op_num_threads = int(intra_op_num_threads)
        if inter_op_num_threads > 0:
            options.inter_op_num_threads = int(inter_op_num_threads)

        session = ort.InferenceSession(
            model_bytes,
            sess_options=options,
            providers=providers,
        )
        active_providers = tuple(from_ort_provider(p) for p in session.get_providers())
        if strict_provider and (not active_providers or active_providers[0] != execution_provider):
            raise ProviderFallbackError(
                f"requested {execution_provider} but session runs {list(active_providers)}"
            )
        return CompiledModel(
            backend=self.name,
            session=session,
            input_names=tuple(item.name for item in session.get_inputs()),
            output_names=tuple(item.name for item in session.get_outputs()),
            providers=active_providers,
        )

    def infer(self, compiled: CompiledModel, feeds: dict[str, Any]) -> list[np.ndarray]:
        return compiled.session.run(None, feeds)


OrtBackend = OrtCpuBackend
