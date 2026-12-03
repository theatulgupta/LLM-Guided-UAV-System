"""Allowlisted ONNX graph passes applied before backend compilation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

from compiler.graph.contracts import verify_dimensional_contracts
from compiler.strategies import Strategy

PassFn = Callable[[onnx.ModelProto], onnx.ModelProto]

_ATTN_BRIDGE_OPS: frozenset[str] = frozenset(
    {"Div", "Mul", "Add", "Sub", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Cast"}
)
_SENSITIVE_OPS: frozenset[str] = frozenset({"Softmax", "Sigmoid", "Resize", "LayerNormalization"})


def onnx_shape_infer(model: onnx.ModelProto) -> onnx.ModelProto:
    try:
        return shape_inference.infer_shapes(model)
    except Exception:
        return model


def eliminate_nop_nodes(model: onnx.ModelProto) -> onnx.ModelProto:
    """Remove single-path Identity and inference Dropout nodes and rewire consumers."""
    updated = onnx.ModelProto()
    updated.CopyFrom(model)
    graph = updated.graph

    graph_inputs = {vi.name for vi in graph.input} | {init.name for init in graph.initializer}
    graph_outputs = {vi.name for vi in graph.output}

    kept_nodes: list[onnx.NodeProto] = []
    remap: dict[str, str] = {}

    def _resolve(name: str) -> str:
        cur = name
        visited: set[str] = set()
        while cur in remap and cur not in visited:
            visited.add(cur)
            cur = remap[cur]
        return cur

    for node in graph.node:
        for i, inp_name in enumerate(node.input):
            if inp_name:
                node.input[i] = _resolve(inp_name)

        if node.op_type in {"Identity", "Dropout"} and len(node.input) >= 1 and len(node.output) >= 1:
            src = node.input[0]
            dst = node.output[0]
            if src and dst and not (src in graph_inputs and dst in graph_outputs):
                if dst not in graph_outputs:
                    remap[dst] = src
                    continue

        kept_nodes.append(node)

    del graph.node[:]
    graph.node.extend(kept_nodes)
    return updated


def _attr_float(node: onnx.NodeProto, name: str, default: float) -> float:
    for attr in node.attribute:
        if attr.name == name:
            return float(attr.f)
    return default


def fuse_bn_into_conv(model: onnx.ModelProto) -> onnx.ModelProto:
    """Algebraically fold BatchNormalization into preceding Conv when Conv output has a single consumer."""
    updated = onnx.ModelProto()
    updated.CopyFrom(model)
    graph = updated.graph

    inits: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init).copy() for init in graph.initializer
    }
    graph_outputs = {vi.name for vi in graph.output}

    consumers_count: dict[str, int] = {}
    for node in graph.node:
        for inp in set(node.input):
            if inp:
                consumers_count[inp] = consumers_count.get(inp, 0) + 1

    conv_by_out: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        if node.op_type == "Conv" and len(node.output) == 1 and node.output[0]:
            conv_by_out[node.output[0]] = node

    removed_bn_indices: set[int] = set()
    modified_inits: dict[str, np.ndarray] = {}

    for idx, node in enumerate(graph.node):
        if node.op_type != "BatchNormalization" or len(node.input) < 5 or len(node.output) < 1:
            continue
        x_name, scale_name, b_name, mean_name, var_name = node.input[:5]
        bn_out = node.output[0]

        if x_name in graph_outputs or consumers_count.get(x_name, 0) != 1:
            continue
        conv_node = conv_by_out.get(x_name)
        if conv_node is None or len(conv_node.input) < 2:
            continue

        w_name = conv_node.input[1]
        c_bias_name = conv_node.input[2] if len(conv_node.input) >= 3 and conv_node.input[2] else None

        if consumers_count.get(w_name, 0) != 1:
            continue
        if not all(k in inits for k in (w_name, scale_name, b_name, mean_name, var_name)):
            continue
        if c_bias_name is not None and (c_bias_name not in inits or consumers_count.get(c_bias_name, 0) != 1):
            continue

        W = inits[w_name].astype(np.float64)
        scale = inits[scale_name].astype(np.float64).reshape(-1)
        B = inits[b_name].astype(np.float64).reshape(-1)
        mean = inits[mean_name].astype(np.float64).reshape(-1)
        var = inits[var_name].astype(np.float64).reshape(-1)
        eps = _attr_float(node, "epsilon", 1e-5)

        if W.shape[0] != scale.shape[0]:
            continue

        orig_dtype = inits[w_name].dtype
        factor = scale / np.sqrt(var + eps)
        reshape_dims = (W.shape[0],) + (1,) * (W.ndim - 1)
        W_fused = (W * factor.reshape(reshape_dims)).astype(orig_dtype)

        if c_bias_name is not None:
            c_bias = inits[c_bias_name].astype(np.float64).reshape(-1)
        else:
            c_bias = np.zeros_like(mean)
            c_bias_name = f"{conv_node.name or w_name}_fused_bias"
            if len(conv_node.input) == 2:
                conv_node.input.append(c_bias_name)
            else:
                conv_node.input[2] = c_bias_name

        b_fused = ((c_bias - mean) * factor + B).astype(orig_dtype)

        inits[w_name] = W_fused
        inits[c_bias_name] = b_fused
        modified_inits[w_name] = W_fused
        modified_inits[c_bias_name] = b_fused

        conv_node.output[0] = bn_out
        conv_by_out[bn_out] = conv_node
        removed_bn_indices.add(idx)

    if not removed_bn_indices:
        return updated

    kept_nodes = [n for i, n in enumerate(graph.node) if i not in removed_bn_indices]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    used_inputs = {inp for n in graph.node for inp in n.input if inp}
    new_init_map: dict[str, onnx.TensorProto] = {}
    for init in graph.initializer:
        if init.name in modified_inits:
            new_init_map[init.name] = numpy_helper.from_array(modified_inits[init.name], name=init.name)
        elif init.name in used_inputs:
            new_init_map[init.name] = init
    for name, arr in modified_inits.items():
        if name not in new_init_map and name in used_inputs:
            new_init_map[name] = numpy_helper.from_array(arr, name=name)

    del graph.initializer[:]
    graph.initializer.extend(new_init_map.values())
    return onnx_shape_infer(updated)


def find_sensitive_quant_nodes(model: onnx.ModelProto) -> list[str]:
    """Identify attention MatMul->Softmax chains, Softmax/Sigmoid/Resize, and terminal head nodes to exclude from INT8."""
    graph = model.graph
    nodes = list(graph.node)
    consumers_of: dict[str, list[int]] = {}
    producer_of: dict[str, int] = {}

    for idx, node in enumerate(nodes):
        for out_name in node.output:
            if out_name:
                producer_of[out_name] = idx
        for in_name in set(node.input):
            if in_name:
                consumers_of.setdefault(in_name, []).append(idx)

    excluded: set[str] = set()

    for idx, node in enumerate(nodes):
        if not node.name:
            continue
        if node.op_type in _SENSITIVE_OPS:
            excluded.add(node.name)

        if node.op_type == "MatMul" and node.output:
            frontier = [node.output[0]]
            path_nodes = [node.name]
            matched_softmax_idx: int | None = None
            for _hop in range(3):
                next_frontier: list[str] = []
                for t_name in frontier:
                    for c_idx in consumers_of.get(t_name, ()):
                        c_node = nodes[c_idx]
                        if c_node.name:
                            path_nodes.append(c_node.name)
                        if c_node.op_type == "Softmax":
                            matched_softmax_idx = c_idx
                            break
                        if c_node.op_type in _ATTN_BRIDGE_OPS and c_node.output:
                            next_frontier.extend(o for o in c_node.output if o)
                    if matched_softmax_idx is not None:
                        break
                if matched_softmax_idx is not None or not next_frontier:
                    break
                frontier = next_frontier

            if matched_softmax_idx is not None:
                excluded.update(n for n in path_nodes if n)
                sm_node = nodes[matched_softmax_idx]
                if sm_node.output:
                    for post_idx in consumers_of.get(sm_node.output[0], ()):
                        if nodes[post_idx].op_type == "MatMul" and nodes[post_idx].name:
                            excluded.add(nodes[post_idx].name)

    back_frontier = [vi.name for vi in graph.output if vi.name]
    for _hop in range(3):
        prev_tensors: list[str] = []
        for t_name in back_frontier:
            p_idx = producer_of.get(t_name)
            if p_idx is None:
                continue
            p_node = nodes[p_idx]
            if p_node.op_type in {"Concat", "Split", "Reshape", "Transpose", "Sub", "Div", "Add", "Mul", "Sigmoid", "Softmax", "Conv"}:
                if p_node.name:
                    excluded.add(p_node.name)
                if p_node.op_type != "Conv":
                    prev_tensors.extend(inp for inp in p_node.input if inp)
        back_frontier = prev_tensors

    return sorted(excluded)


def exclude_sensitive_quant_nodes(model: onnx.ModelProto) -> onnx.ModelProto:
    """Tag the ONNX model metadata so quantize_model_bytes excludes sensitive attention/head nodes."""
    updated = onnx.ModelProto()
    updated.CopyFrom(model)
    for prop in updated.metadata_props:
        if prop.key == "nnc_exclude_sensitive_quant":
            prop.value = "true"
            return updated
    entry = updated.metadata_props.add()
    entry.key = "nnc_exclude_sensitive_quant"
    entry.value = "true"
    return updated


class PassRegistry:
    """Extensible registry mapping allowlisted pass names to graph pass callables (OCP)."""

    def __init__(self, passes: dict[str, PassFn] | None = None) -> None:
        self._passes: dict[str, PassFn] = dict(passes or {})

    def register(self, name: str, fn: PassFn) -> None:
        """Register or replace a graph pass function."""
        self._passes[name] = fn

    def names(self) -> tuple[str, ...]:
        """Return registered pass names."""
        return tuple(self._passes)

    def apply(self, name: str, model: onnx.ModelProto) -> onnx.ModelProto:
        """Apply a registered pass or raise ValueError if unknown."""
        fn = self._passes.get(name)
        if fn is None:
            raise ValueError(f"pass {name!r} is not allowlisted; allowed={sorted(self._passes)}")
        return fn(model)

    def apply_strategy(
        self,
        model: onnx.ModelProto,
        strategy: Strategy,
        *,
        verify_contracts: bool = True,
    ) -> onnx.ModelProto:
        """Sequentially apply a strategy's passes and optionally verify dimensional contracts."""
        updated = onnx.ModelProto()
        updated.CopyFrom(model)
        for name in strategy.passes:
            updated = self.apply(name, updated)
        if verify_contracts:
            verify_dimensional_contracts(updated)
        return updated


ALLOWED_PASSES: dict[str, PassFn] = {
    "onnx_shape_infer": onnx_shape_infer,
    "eliminate_nop_nodes": eliminate_nop_nodes,
    "fuse_bn_into_conv": fuse_bn_into_conv,
    "exclude_sensitive_quant_nodes": exclude_sensitive_quant_nodes,
}
DEFAULT_PASS_REGISTRY = PassRegistry(ALLOWED_PASSES)


def apply_pass(name: str, model: onnx.ModelProto) -> onnx.ModelProto:
    """Apply a named pass using DEFAULT_PASS_REGISTRY."""
    if name in ALLOWED_PASSES and name not in DEFAULT_PASS_REGISTRY._passes:
        DEFAULT_PASS_REGISTRY.register(name, ALLOWED_PASSES[name])
    return DEFAULT_PASS_REGISTRY.apply(name, model)


def apply_strategy(
    model: onnx.ModelProto,
    strategy: Strategy,
    *,
    verify_contracts: bool = True,
) -> onnx.ModelProto:
    """Apply all passes configured on `strategy` and verify contracts when requested."""
    return DEFAULT_PASS_REGISTRY.apply_strategy(
        model,
        strategy,
        verify_contracts=verify_contracts,
    )
