"""CPU-compatible ONNX model quantization helpers (FP32, INT8 dynamic/static, optional FP16)."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Iterable

import numpy as np
import onnx

from compiler.optimization.passes import find_sensitive_quant_nodes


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
    # Check whether the exclude_sensitive_quant_nodes pass tagged this model.
    return any(
        prop.key == "nnc_exclude_sensitive_quant" and prop.value == "true"
        for prop in model.metadata_props
    )


def _ensure_node_names(model: onnx.ModelProto) -> bool:
    # Assign unique deterministic names to unnamed nodes so nodes_to_exclude works reliably.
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
    # Exclude Conv nodes with bias or group > 1 because ORT CPU lacks ConvInteger support for them.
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


def quantize_model_bytes(
    model_bytes: bytes,
    precision: str,
    *,
    calibration_samples: list[np.ndarray] | None = None,
    calibration_images: list[Path | str] | None = None,
    exclude_sensitive_nodes: bool = False,
) -> bytes:
    """Transform serialized ONNX bytes according to an allowlisted precision mode."""

    if precision == "fp32":
        return model_bytes

    if precision == "fp16":
        try:
            from onnxconverter_common import float16  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "fp16 precision requires 'onnxconverter-common' to be installed"
            ) from exc
        model = onnx.load_from_string(model_bytes)
        fp16_model = float16.convert_float_to_fp16(model, keep_io_types=True)
        return fp16_model.SerializeToString()

    if precision in {"int8_dynamic", "int8_static"}:
        from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static

        model = onnx.load_from_string(model_bytes)
        if _ensure_node_names(model):
            model_bytes = model.SerializeToString()
        use_sensitive_exclusion = exclude_sensitive_nodes or _has_sensitive_exclusion_tag(model)

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "in.onnx"
            out_path = Path(tmpdir) / "out.onnx"
            in_path.write_bytes(model_bytes)

            if precision == "int8_dynamic":
                # Always exclude biased/grouped Conv nodes that crash ORT CPU ConvInteger.
                dyn_exclude_set = set(_ort_cpu_incompatible_dynamic_conv_nodes(model))
                if use_sensitive_exclusion:
                    dyn_exclude_set.update(find_sensitive_quant_nodes(model))
                quantize_dynamic(
                    model_input=str(in_path),
                    model_output=str(out_path),
                    weight_type=QuantType.QInt8,
                    per_channel=False,
                    nodes_to_exclude=sorted(dyn_exclude_set),
                )
            else:
                inits = {init.name for init in model.graph.initializer}
                inputs = [inp for inp in model.graph.input if inp.name not in inits]
                if not inputs:
                    raise RuntimeError("cannot run int8_static without a non-initializer graph input")
                inp = inputs[0]
                shape = [
                    int(d.dim_value) if d.HasField("dim_value") and d.dim_value > 0 else 1
                    for d in inp.type.tensor_type.shape.dim
                ]
                if calibration_images:
                    from compiler.evaluation.image_calibration import ImageCalibrationDataReader

                    th = shape[2] if len(shape) == 4 else 640
                    tw = shape[3] if len(shape) == 4 else 640
                    reader = ImageCalibrationDataReader(calibration_images, inp.name, target_hw=(th, tw))
                else:
                    samples = calibration_samples
                    if not samples:
                        rng = np.random.default_rng(0)
                        samples = [rng.random(shape, dtype=np.float32) for _ in range(8)]
                    reader = _ArrayCalibrationReader(inp.name, samples)

                if use_sensitive_exclusion:
                    exclude_nodes = find_sensitive_quant_nodes(model)
                else:
                    exclude_nodes = [
                        n.name for n in model.graph.node if n.name and ("model.22" in n.name or n.op_type == "Softmax")
                    ]
                quantize_static(
                    model_input=str(in_path),
                    model_output=str(out_path),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    per_channel=True,
                    weight_type=QuantType.QInt8,
                    activation_type=QuantType.QUInt8,
                    nodes_to_exclude=exclude_nodes,
                )
            return out_path.read_bytes()

    raise ValueError(f"unsupported precision mode: {precision!r}")
