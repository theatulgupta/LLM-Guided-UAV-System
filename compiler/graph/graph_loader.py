"""Load and validate ONNX models for static analysis and compilation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import onnx
from onnx import TensorProto, checker
from onnx.external_data_helper import convert_model_from_external_data

from compiler.utils import sha256_bytes, sha256_file


@dataclass(frozen=True, slots=True)
class LoadedGraph:
    model: onnx.ModelProto
    source: str
    sha256: str
    bytes: bytes

    @property
    def opset(self) -> int:
        imports = list(self.model.opset_import)
        return int(imports[0].version) if imports else 0

    @property
    def ir_version(self) -> int:
        return int(self.model.ir_version)


def load_graph(path: Path, *, check: bool = True) -> LoadedGraph:
    """Load an ONNX model from disk and embed any external tensor data in memory.

    Downstream quantization and backend passes serialize models into temporary
    directories, so external `.onnx.data` tensors must be internalized up front
    while preserving the original proto SHA-256 for history matching.
    """
    raw = path.read_bytes()
    stub = onnx.load_from_string(raw)
    has_ext = any(init.data_location == TensorProto.EXTERNAL for init in stub.graph.initializer) or any(
        attr.HasField("t") and attr.t.data_location == TensorProto.EXTERNAL
        for node in stub.graph.node
        for attr in node.attribute
    )
    if has_ext:
        model = onnx.load(str(path), load_external_data=True)
        convert_model_from_external_data(model)
        data = model.SerializeToString()
    else:
        model = stub
        data = raw
    if check:
        checker.check_model(model)
    return LoadedGraph(model=model, source=str(path), sha256=sha256_file(path), bytes=data)


def load_graph_bytes(data: bytes, *, source: str = "<bytes>", check: bool = True) -> LoadedGraph:
    model = onnx.load_from_string(data)
    if check:
        checker.check_model(model)
    return LoadedGraph(model=model, source=source, sha256=sha256_bytes(data), bytes=data)
