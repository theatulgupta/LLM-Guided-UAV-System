"""Frozen deployment bundle export/load connecting ground tuning to on-board ROS 2 nodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from compiler.config import get_settings
from compiler.graph.graph_loader import load_graph
from compiler.optimization.passes import apply_strategy
from compiler.optimization.quantizer import (
    DEFAULT_QUANTIZER_REGISTRY,
    QuantizationContext,
    count_quantized_ops,
)
from compiler.strategies import Strategy, strategy_from_saved
from compiler.utils import sha256_file, utc_now_iso

DEPLOYMENT_SCHEMA_VERSION = get_settings().deploy.schema_version


def export_deployment(
    model_path: Path,
    strategy: Strategy,
    out_dir: Path,
    *,
    name: str | None = None,
    calibration_images: list[Path | str] | None = None,
    provenance: dict[str, Any] | None = None,
    verify: bool = True,
) -> Path:
    """Apply passes/quantization once, verify compilation, and write .deploy.onnx + .deploy.json."""
    loaded = load_graph(model_path, check=True)
    optimized = apply_strategy(loaded.model, strategy, verify_contracts=True)
    q_ctx = QuantizationContext(
        calibration_images=calibration_images,
        exclude_sensitive_nodes=("exclude_sensitive_quant_nodes" in strategy.passes),
        execution_provider=strategy.execution_provider,
    )
    prepared = DEFAULT_QUANTIZER_REGISTRY.quantize(optimized.SerializeToString(), strategy.precision, q_ctx)
    q_ops = count_quantized_ops(prepared)
    precision_effective = (
        strategy.precision
        if (strategy.precision not in {"int8_dynamic", "int8_static"} or q_ops > 0)
        else "fp32 (no ops quantized)"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name or model_path.stem
    onnx_path = out_dir / f"{stem}.deploy.onnx"
    onnx_path.write_bytes(prepared)

    manifest: dict[str, Any] = {
        "schema_version": DEPLOYMENT_SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "source_model": {"path": str(model_path), "sha256": loaded.sha256},
        "artifact": {"path": onnx_path.name, "sha256": sha256_file(onnx_path), "bytes": len(prepared)},
        "strategy": {"name": strategy.name, "passes": list(strategy.passes), "config": strategy.config_dict()},
        "quantization": {
            "precision_requested": strategy.precision,
            "precision_effective": precision_effective,
            "quantized_op_count": q_ops,
        },
        "session": {
            "graph_opt": strategy.ort_graph_opt,
            "execution_provider": strategy.execution_provider,
            "execution_mode": strategy.execution_mode,
            "intra_op_num_threads": strategy.intra_op_num_threads,
            "inter_op_num_threads": strategy.inter_op_num_threads,
            "enable_mem_pattern": strategy.enable_mem_pattern,
            "precision": strategy.precision,
        },
        "provenance": provenance or {},
    }
    if verify:
        from nnc.backends.ort_cpu import OrtCpuBackend

        compiled = OrtCpuBackend().compile(prepared, **manifest["session"])
        manifest["verified_providers"] = list(compiled.providers)

    json_path = out_dir / f"{stem}.deploy.json"
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return json_path


def load_deployment(json_path: Path) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    """Load deployment ONNX bytes, session kwargs, and manifest while verifying SHA-256."""
    manifest = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != DEPLOYMENT_SCHEMA_VERSION:
        raise ValueError(f"unsupported deployment schema {manifest.get('schema_version')!r}")
    onnx_path = Path(json_path).parent / manifest["artifact"]["path"]
    if sha256_file(onnx_path) != manifest["artifact"]["sha256"]:
        raise ValueError(f"artifact hash mismatch for {onnx_path}")
    return onnx_path.read_bytes(), dict(manifest["session"]), manifest


def strategy_from_result(entry: dict[str, Any]) -> Strategy:
    """Extract a Strategy cleanly from a run record, measurement, or config dict."""
    if "strategy" in entry and isinstance(entry["strategy"], dict) and "config" in entry["strategy"]:
        return strategy_from_saved(entry["strategy"])
    return strategy_from_saved(entry)
