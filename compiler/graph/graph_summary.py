"""Compact graph summary consumed by the recommendation engine (and tests)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from compiler.graph.graph_analyzer import analyze_graph
from compiler.graph.graph_loader import LoadedGraph

MAX_PROMPT_OP_TYPES = 10
MAX_PROMPT_IO_TENSORS = 4
MAX_PROMPT_NOTES = 4


@dataclass(frozen=True, slots=True)
class GraphSummary:
    source: str
    sha256: str
    opset: int
    ir_version: int
    producer: str
    node_count: int
    op_counts: dict[str, int]
    param_count: int
    initializer_bytes: int
    estimated_flops: int | None
    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    notes: tuple[str, ...]
    has_dynamic_axes: bool = False
    max_intermediate_tensor_mb: float | None = None
    compute_profile: dict[str, Any] = field(default_factory=dict)
    topology: dict[str, int] = field(default_factory=dict)
    motifs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def prompt_dict(
        self,
        *,
        max_ops: int = MAX_PROMPT_OP_TYPES,
        max_io: int = MAX_PROMPT_IO_TENSORS,
        max_notes: int = MAX_PROMPT_NOTES,
    ) -> dict[str, Any]:
        """Return the compact GraphContext representation for the LLM prompt."""
        model_name = Path(self.source).name if self.source and self.source != "<bytes>" else self.source
        weight_mb = round(self.initializer_bytes / (1024.0 * 1024.0), 4)
        gflops = round(self.estimated_flops / 1e9, 6) if self.estimated_flops is not None else None

        ordered_ops = sorted(self.op_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top_ops: dict[str, int] = {k: int(v) for k, v in ordered_ops[: max(1, max_ops)]}
        if len(ordered_ops) > max(1, max_ops):
            top_ops["_other_ops"] = sum(int(v) for _, v in ordered_ops[max(1, max_ops) :])

        in_list = [
            {"shape": item.get("shape"), "dtype": item.get("dtype")}
            for item in self.inputs[: max(1, max_io)]
        ]
        out_list = [
            {"shape": item.get("shape"), "dtype": item.get("dtype")}
            for item in self.outputs[: max(1, max_io)]
        ]
        io_block: dict[str, Any] = {
            "inputs": in_list,
            "outputs": out_list,
            "has_dynamic_axes": self.has_dynamic_axes,
            "max_intermediate_tensor_mb": self.max_intermediate_tensor_mb,
        }
        if len(self.inputs) > max(1, max_io):
            io_block["_omitted_inputs"] = len(self.inputs) - max(1, max_io)
        if len(self.outputs) > max(1, max_io):
            io_block["_omitted_outputs"] = len(self.outputs) - max(1, max_io)

        out: dict[str, Any] = {
            "schema": "GraphContext",
            "model": {
                "name": model_name,
                "opset": self.opset,
                "node_count": self.node_count,
                "param_count": self.param_count,
                "weight_mb": weight_mb,
                "estimated_gflops": gflops,
            },
            "io": io_block,
            "compute_profile": dict(self.compute_profile),
            "topology": dict(self.topology),
            "motifs": dict(self.motifs),
            "op_counts_top10": top_ops,
        }
        if self.notes and max_notes > 0:
            out["notes"] = list(self.notes[:max_notes])
            if len(self.notes) > max_notes:
                out["_omitted_notes"] = len(self.notes) - max_notes
        return out


def summarize_graph(loaded: LoadedGraph) -> GraphSummary:
    stats = analyze_graph(loaded)
    notes = _notes(stats)
    return GraphSummary(
        source=loaded.source,
        sha256=loaded.sha256,
        opset=int(stats["opset"]),
        ir_version=int(stats["ir_version"]),
        producer=str(stats["producer"]),
        node_count=int(stats["node_count"]),
        op_counts=dict(stats["op_counts"]),  # type: ignore[arg-type]
        param_count=int(stats["param_count"]),
        initializer_bytes=int(stats["initializer_bytes"]),
        estimated_flops=stats["estimated_flops"],  # type: ignore[arg-type]
        inputs=list(stats["inputs"]),  # type: ignore[arg-type]
        outputs=list(stats["outputs"]),  # type: ignore[arg-type]
        notes=notes,
        has_dynamic_axes=bool(stats.get("has_dynamic_axes", False)),
        max_intermediate_tensor_mb=stats.get("max_intermediate_tensor_mb"),  # type: ignore[arg-type]
        compute_profile=dict(stats.get("compute_profile") or {}),  # type: ignore[arg-type]
        topology=dict(stats.get("topology") or {}),  # type: ignore[arg-type]
        motifs=dict(stats.get("motifs") or {}),  # type: ignore[arg-type]
    )


def _notes(stats: dict[str, object]) -> tuple[str, ...]:
    op_counts = stats["op_counts"]
    assert isinstance(op_counts, dict)
    motifs = stats.get("motifs")
    motifs_dict = motifs if isinstance(motifs, dict) else {}
    topology = stats.get("topology")
    topo_dict = topology if isinstance(topology, dict) else {}

    notes: list[str] = []
    if op_counts.get("Flatten") and op_counts.get("Gemm"):
        notes.append("classifier head is Flatten+Gemm; Gemm K must match Flatten width")
    if op_counts.get("Conv") and not op_counts.get("BatchNormalization"):
        notes.append("conv without BatchNormalization; BN fusion is not applicable")
    if int(stats["param_count"]) < 10_000:  # type: ignore[arg-type]
        notes.append("tiny parameter count; CPU latency is dominated by overhead")
    if bool(stats.get("has_dynamic_axes")):
        notes.append("dynamic or unknown tensor dimensions present")
    if int(motifs_dict.get("depthwise_conv_count", 0) or 0) > 0:
        notes.append("depthwise convolutions present in graph")
    if int(motifs_dict.get("matmul_softmax_adjacent", 0) or 0) > 0:
        notes.append("MatMul->Softmax attention motif detected")
    if int(topo_dict.get("max_parallel_width", 0) or 0) >= 2 and int(topo_dict.get("multi_consumer_tensors", 0) or 0) >= 2:
        notes.append("multi-branch DAG structure detected")
    return tuple(notes)
