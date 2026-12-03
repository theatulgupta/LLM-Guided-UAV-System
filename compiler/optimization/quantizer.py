"""Extensible ONNX precision quantizer strategy hierarchy and registry (SOLID/OCP)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Iterable

import numpy as np
import onnx

from compiler.config import get_settings
from compiler.optimization.passes import find_sensitive_quant_nodes


class QuantizationError(ValueError):
    """Quantization failed or lacked required representative calibration inputs."""


class _ArrayCalibrationReader:
    """Minimal CalibrationDataReader compatible with onnxruntime.quantization."""

    def __init__(self, input_name: str, samples: Iterable[np.ndarray]) -> None:
        self._input_name = input_name
        self._iter = iter(samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        sample = next(self._iter, None)
        if sample is None:
            return None
        return {self._input_name: sample}


def _has_sensitive_exclusion_tag(model: onnx.ModelProto) -> bool:
    """Return True if the exclude_sensitive_quant_nodes pass tagged this model."""
    return any(
        prop.key == "nnc_exclude_sensitive_quant" and prop.value == "true"
        for prop in model.metadata_props
    )


def _ensure_node_names(model: onnx.ModelProto) -> bool:
    """Assign unique deterministic names to unnamed nodes so nodes_to_exclude works reliably."""
    used = {node.name for node in model.graph.node if node.name}
    mutated = False
    for idx, node in enumerate(model.graph.node):
        if not node.name:
            candidate = f"{node.op_type}_{idx}"
            suffix = 1
            while candidate in used:
                candidate = f"{node.op_type}_{idx}_{suffix}"
                suffix += 1
            node.name = candidate
            used.add(candidate)
            mutated = True
    return mutated


def _ort_cpu_incompatible_dynamic_conv_nodes(model: onnx.ModelProto) -> list[str]:
    """Identify Conv nodes with bias or group > 1 unsupported by ORT CPU ConvInteger."""
    bad: list[str] = []
    for node in model.graph.node:
        if node.op_type != "Conv" or not node.name:
            continue
        has_bias = len(node.input) >= 3 and bool(node.input[2])
        group = 1
        for attr in node.attribute:
            if attr.name == "group":
                group = int(attr.i)
                break
        if has_bias or group > 1:
            bad.append(node.name)
    return bad


def count_quantized_ops(model_bytes: bytes) -> int:
    """Count explicit quantized/integer operators inside serialized ONNX bytes."""
    q_types = get_settings().quantization.quantized_op_types
    model = onnx.load_from_string(model_bytes)
    return sum(
        1
        for node in model.graph.node
        if node.op_type in q_types or node.op_type.startswith("QLinear")
    )


def _preprocess_for_dynamic_quant(in_path: Path, pre_path: Path) -> tuple[Path, str | None]:
    # Run ORT shape inference preprocessing so Gemm(transB=1) graphs (EfficientNet/Swin)
    # do not trigger ShapeInferenceError inside quantize_dynamic.
    from onnxruntime.quantization.shape_inference import quant_pre_process

    last_err: str | None = None
    for skip_sym in get_settings().quantization.dynamic_preprocess_attempts:
        try:
            quant_pre_process(str(in_path), str(pre_path), skip_symbolic_shape=skip_sym)
            if pre_path.is_file() and pre_path.stat().st_size > 0:
                note = f"symbolic_shape_skipped={skip_sym}" if skip_sym else None
                return pre_path, note
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
            continue
    return in_path, last_err


@dataclass(frozen=True, slots=True)
class QuantizationContext:
    """Inputs and options passed cleanly into a QuantizationStrategy."""

    calibration_samples: list[np.ndarray] | None = None
    calibration_images: list[Path | str] | None = None
    exclude_sensitive_nodes: bool = False
    allow_random_calibration: bool = False
    execution_provider: str = "CPUExecutionProvider"


class QuantizationStrategy(ABC):
    """Abstract strategy transforming ONNX bytes to a target precision."""

    precision: str

    @abstractmethod
    def quantize(self, model_bytes: bytes, context: QuantizationContext) -> bytes:
        """Transform serialized ONNX bytes cleanly without mutating inputs."""

    def quantize_with_info(
        self,
        model_bytes: bytes,
        context: QuantizationContext,
    ) -> tuple[bytes, dict[str, object]]:
        """Quantize bytes and return structured diagnostic metadata alongside the payload."""
        out_bytes = self.quantize(model_bytes, context)
        q_ops = count_quantized_ops(out_bytes)
        return out_bytes, {
            "precision_requested": self.precision,
            "execution_provider": context.execution_provider,
            "quantized_op_count": q_ops,
            "precision_effective": self.precision,
        }


class Fp32Quantizer(QuantizationStrategy):
    """Identity precision strategy keeping FP32 model weights and activations."""

    precision = "fp32"

    def quantize(self, model_bytes: bytes, context: QuantizationContext) -> bytes:
        _ = context
        return model_bytes

    def quantize_with_info(
        self,
        model_bytes: bytes,
        context: QuantizationContext,
    ) -> tuple[bytes, dict[str, object]]:
        return model_bytes, {
            "precision_requested": "fp32",
            "execution_provider": context.execution_provider,
            "quantized_op_count": 0,
            "precision_effective": "fp32",
        }


class Fp16Quantizer(QuantizationStrategy):
    """FP16 conversion strategy via onnxconverter-common (native pass-through on TensorRT)."""

    precision = "fp16"

    def quantize_with_info(
        self,
        model_bytes: bytes,
        context: QuantizationContext,
    ) -> tuple[bytes, dict[str, object]]:
        if context.execution_provider == "TensorRTExecutionProvider":
            return model_bytes, {
                "precision_requested": "fp16",
                "execution_provider": context.execution_provider,
                "quantized_op_count": 0,
                "precision_effective": "fp16 (TensorRT native trt_fp16_enable)",
            }
        try:
            from onnxconverter_common import float16  # type: ignore[import-not-found]
        except ImportError as exc:
            raise QuantizationError("fp16 precision requires 'onnxconverter-common' to be installed") from exc
        model = onnx.load_from_string(model_bytes)
        fp16_model = float16.convert_float_to_fp16(model, keep_io_types=True)
        return fp16_model.SerializeToString(), {
            "precision_requested": "fp16",
            "execution_provider": context.execution_provider,
            "quantized_op_count": 0,
            "precision_effective": "fp16 (converted model)",
        }

    def quantize(self, model_bytes: bytes, context: QuantizationContext) -> bytes:
        out_bytes, _ = self.quantize_with_info(model_bytes, context)
        return out_bytes


class Int8DynamicQuantizer(QuantizationStrategy):
    """Dynamic INT8 quantization with pre-processing and ORT ConvInteger safety exclusions."""

    precision = "int8_dynamic"

    def quantize_with_info(
        self,
        model_bytes: bytes,
        context: QuantizationContext,
    ) -> tuple[bytes, dict[str, object]]:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        model = onnx.load_from_string(model_bytes)
        if _ensure_node_names(model):
            model_bytes = model.SerializeToString()
        use_sensitive_exclusion = context.exclude_sensitive_nodes or _has_sensitive_exclusion_tag(model)

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "in.onnx"
            out_path = Path(tmpdir) / "out.onnx"
            in_path.write_bytes(model_bytes)

            pre_path, pre_err = _preprocess_for_dynamic_quant(in_path, Path(tmpdir) / "pre.onnx")
            prep_model = onnx.load(str(pre_path))
            if _ensure_node_names(prep_model):
                onnx.save(prep_model, str(pre_path))
            incompatible = _ort_cpu_incompatible_dynamic_conv_nodes(prep_model)
            dyn_exclude_set = set(incompatible)
            if use_sensitive_exclusion:
                dyn_exclude_set.update(find_sensitive_quant_nodes(prep_model))
            quantize_dynamic(
                model_input=str(pre_path),
                model_output=str(out_path),
                weight_type=QuantType.QInt8,
                per_channel=False,
                nodes_to_exclude=sorted(dyn_exclude_set),
            )
            out_bytes = out_path.read_bytes()

        q_ops = count_quantized_ops(out_bytes)
        return out_bytes, {
            "precision_requested": "int8_dynamic",
            "execution_provider": context.execution_provider,
            "preprocess_error": pre_err,
            "skipped_conv_without_cpu_kernel": len(incompatible),
            "excluded_node_count": len(dyn_exclude_set),
            "quantized_op_count": q_ops,
            "precision_effective": "int8_dynamic" if q_ops > 0 else "fp32 (no ops quantized)",
        }

    def quantize(self, model_bytes: bytes, context: QuantizationContext) -> bytes:
        out_bytes, _ = self.quantize_with_info(model_bytes, context)
        return out_bytes


class Int8StaticQuantizer(QuantizationStrategy):
    """QDQ static INT8 quantization requiring explicit representative calibration data."""

    precision = "int8_static"

    def quantize_with_info(
        self,
        model_bytes: bytes,
        context: QuantizationContext,
    ) -> tuple[bytes, dict[str, object]]:
        from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

        model = onnx.load_from_string(model_bytes)
        if _ensure_node_names(model):
            model_bytes = model.SerializeToString()

        inits = {init.name for init in model.graph.initializer}
        inputs = [inp for inp in model.graph.input if inp.name not in inits]
        if not inputs:
            raise QuantizationError("cannot run int8_static without a non-initializer graph input")
        inp = inputs[0]
        shape = [
            int(d.dim_value) if d.HasField("dim_value") and d.dim_value > 0 else 1
            for d in inp.type.tensor_type.shape.dim
        ]
        default_hw = get_settings().quantization.default_static_target_hw

        if context.calibration_images:
            from compiler.evaluation.image_calibration import ImageCalibrationDataReader

            th = shape[2] if len(shape) == 4 else default_hw[0]
            tw = shape[3] if len(shape) == 4 else default_hw[1]
            reader = ImageCalibrationDataReader(context.calibration_images, inp.name, target_hw=(th, tw))
            cal_meta: dict[str, object] = {"kind": "images", "count": len(context.calibration_images)}
        elif context.calibration_samples:
            reader = _ArrayCalibrationReader(inp.name, context.calibration_samples)
            cal_meta = {"kind": "arrays", "count": len(context.calibration_samples)}
        elif context.allow_random_calibration:
            rng = np.random.default_rng(0)
            samples = [rng.random(shape, dtype=np.float32) for _ in range(8)]
            reader = _ArrayCalibrationReader(inp.name, samples)
            cal_meta = {"kind": "random_tensors", "count": 8}
        else:
            raise QuantizationError(
                "int8_static precision requires explicit calibration_images or calibration_samples; "
                "refusing synthetic random calibration"
            )

        use_sensitive_exclusion = context.exclude_sensitive_nodes or _has_sensitive_exclusion_tag(model)
        exclude_nodes = find_sensitive_quant_nodes(model) if use_sensitive_exclusion else []
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "in.onnx"
            out_path = Path(tmpdir) / "out.onnx"
            in_path.write_bytes(model_bytes)
            pre_path, pre_err = _preprocess_for_dynamic_quant(in_path, Path(tmpdir) / "pre.onnx")
            prep_model = onnx.load(str(pre_path))
            if _ensure_node_names(prep_model):
                onnx.save(prep_model, str(pre_path))
            exclude_nodes = find_sensitive_quant_nodes(prep_model) if use_sensitive_exclusion else []
            quantize_static(
                model_input=str(pre_path),
                model_output=str(out_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                weight_type=QuantType.QInt8,
                activation_type=QuantType.QUInt8,
                nodes_to_exclude=exclude_nodes,
            )
            out_bytes = out_path.read_bytes()

        q_ops = count_quantized_ops(out_bytes)
        return out_bytes, {
            "precision_requested": "int8_static",
            "execution_provider": context.execution_provider,
            "preprocess_error": pre_err,
            "calibration": cal_meta,
            "excluded_node_count": len(exclude_nodes),
            "quantized_op_count": q_ops,
            "precision_effective": "int8_static" if q_ops > 0 else "fp32 (no ops quantized)",
        }

    def quantize(self, model_bytes: bytes, context: QuantizationContext) -> bytes:
        out_bytes, _ = self.quantize_with_info(model_bytes, context)
        return out_bytes


class QuantizerRegistry:
    """Extensible registry mapping precision names to QuantizationStrategy instances (OCP)."""

    def __init__(self) -> None:
        self._strategies: dict[str, QuantizationStrategy] = {}

    def register(self, strategy: QuantizationStrategy) -> None:
        """Register or replace a precision quantization strategy."""
        self._strategies[strategy.precision] = strategy

    def get(self, precision: str) -> QuantizationStrategy:
        """Look up a registered precision strategy or raise ValueError."""
        strategy = self._strategies.get(precision)
        if strategy is None:
            raise ValueError(f"unsupported precision mode: {precision!r}")
        return strategy

    def quantize(self, model_bytes: bytes, precision: str, context: QuantizationContext) -> bytes:
        """Dispatch quantization to the registered strategy for `precision`."""
        return self.get(precision).quantize(model_bytes, context)

    def quantize_with_info(
        self,
        model_bytes: bytes,
        precision: str,
        context: QuantizationContext,
    ) -> tuple[bytes, dict[str, object]]:
        """Dispatch quantization and return both serialized bytes and audit metadata."""
        return self.get(precision).quantize_with_info(model_bytes, context)


DEFAULT_QUANTIZER_REGISTRY = QuantizerRegistry()
DEFAULT_QUANTIZER_REGISTRY.register(Fp32Quantizer())
DEFAULT_QUANTIZER_REGISTRY.register(Fp16Quantizer())
DEFAULT_QUANTIZER_REGISTRY.register(Int8DynamicQuantizer())
DEFAULT_QUANTIZER_REGISTRY.register(Int8StaticQuantizer())


def quantize_model(
    model_bytes: bytes,
    precision: str,
    *,
    calibration_samples: list[np.ndarray] | None = None,
    calibration_images: list[Path | str] | None = None,
    exclude_sensitive_nodes: bool = False,
    allow_random_calibration: bool = False,
    execution_provider: str = "CPUExecutionProvider",
) -> tuple[bytes, dict[str, object]]:
    """Quantize ONNX model bytes and return (quantized_bytes, diagnostics)."""
    context = QuantizationContext(
        calibration_samples=calibration_samples,
        calibration_images=calibration_images,
        exclude_sensitive_nodes=exclude_sensitive_nodes,
        allow_random_calibration=allow_random_calibration,
        execution_provider=execution_provider,
    )
    return DEFAULT_QUANTIZER_REGISTRY.quantize_with_info(model_bytes, precision, context)


def quantize_model_bytes(
    model_bytes: bytes,
    precision: str,
    *,
    calibration_samples: list[np.ndarray] | None = None,
    calibration_images: list[Path | str] | None = None,
    exclude_sensitive_nodes: bool = False,
    allow_random_calibration: bool = False,
    execution_provider: str = "CPUExecutionProvider",
) -> bytes:
    """Transform serialized ONNX bytes according to an allowlisted precision mode."""
    out_bytes, _ = quantize_model(
        model_bytes,
        precision,
        calibration_samples=calibration_samples,
        calibration_images=calibration_images,
        exclude_sensitive_nodes=exclude_sensitive_nodes,
        allow_random_calibration=allow_random_calibration,
        execution_provider=execution_provider,
    )
    return out_bytes
