"""Graph statistics: op counts, parameter volume, shape-aware FLOPs/MACs, topology, and motifs."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import onnx
from onnx import numpy_helper, shape_inference

from compiler.graph.graph_loader import LoadedGraph

_ELEM_BYTES: dict[str, int] = {
    "float": 4,
    "float32": 4,
    "double": 8,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
    "int32": 4,
    "uint32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "uint16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}

_ACTIVATION_OPS: frozenset[str] = frozenset(
    {
        "Relu",
        "LeakyRelu",
        "Sigmoid",
        "Tanh",
        "Silu",
        "Clip",
        "HardSigmoid",
        "HardSwish",
        "Gelu",
        "Elu",
        "Selu",
    }
)
_MERGE_OPS: frozenset[str] = frozenset({"Concat", "Add", "Sum"})
_QUANT_SENSITIVE_OPS: tuple[str, ...] = ("Softmax", "Sigmoid", "Resize", "LayerNormalization")
_ATTN_BRIDGE_OPS: frozenset[str] = frozenset(
    {"Div", "Mul", "Add", "Sub", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Cast"}
)


def _dims(tensor: onnx.ValueInfoProto) -> list[int | None]:
    out: list[int | None] = []
    if not tensor.type.HasField("tensor_type"):
        return out
    for dim in tensor.type.tensor_type.shape.dim:
        if dim.HasField("dim_value") and dim.dim_value > 0:
            out.append(int(dim.dim_value))
        else:
            out.append(None)
    return out


def _dtype_name(tensor: onnx.ValueInfoProto) -> str:
    if not tensor.type.HasField("tensor_type"):
        return "unknown"
    elem = tensor.type.tensor_type.elem_type
    return onnx.TensorProto.DataType.Name(elem).lower()


def _attr_int(node: onnx.NodeProto, name: str, default: int) -> int:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return default


def _attr_ints(node: onnx.NodeProto, name: str) -> list[int]:
    for attr in node.attribute:
        if attr.name == name:
            return [int(v) for v in attr.ints]
    return []


def _resolved_shape(
    name: str, shapes: dict[str, list[int | None]], *, batch_fallback: int = 1
) -> list[int] | None:
    raw = shapes.get(name)
    if not raw:
        return None
    resolved: list[int] = []
    for idx, d in enumerate(raw):
        if d is not None and d > 0:
            resolved.append(d)
        elif idx == 0:
            resolved.append(batch_fallback)
        else:
            return None
    return resolved


def _infer_shapes_safe(model: onnx.ModelProto) -> onnx.ModelProto:
    try:
        return shape_inference.infer_shapes(model)
    except Exception:
        return model


def _collect_tensor_meta(
    graph: onnx.GraphProto,
    inits: dict[str, Any],
) -> tuple[dict[str, list[int | None]], dict[str, str]]:
    shapes: dict[str, list[int | None]] = {}
    dtypes: dict[str, str] = {}
    for name, arr in inits.items():
        shapes[name] = [int(x) for x in arr.shape]
        dtypes[name] = str(arr.dtype)
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        if vi.type.HasField("tensor_type"):
            shapes[vi.name] = _dims(vi)
            dtypes[vi.name] = _dtype_name(vi)
    return shapes, dtypes


def analyze_graph(loaded: LoadedGraph) -> dict[str, object]:
    model = _infer_shapes_safe(loaded.model)
    graph = model.graph
    op_counts = Counter(node.op_type for node in graph.node)

    param_count = 0
    initializer_bytes = 0
    inits: dict[str, Any] = {}
    for initializer in graph.initializer:
        array = numpy_helper.to_array(initializer)
        inits[initializer.name] = array
        param_count += int(array.size)
        initializer_bytes += int(array.nbytes)

    shapes, dtypes = _collect_tensor_meta(graph, inits)
    flops_breakdown = _estimate_flops_breakdown(graph, op_counts, inits, shapes)
    estimated_flops = flops_breakdown["total_flops"]
    estimated_macs = estimated_flops // 2 if estimated_flops is not None else None
    estimated_gflops = (estimated_flops / 1e9) if estimated_flops is not None else None

    init_names = set(inits.keys())
    inputs = [
        {"name": item.name, "shape": _dims(item), "dtype": _dtype_name(item)}
        for item in graph.input
        if item.name not in init_names
    ]
    outputs = [
        {"name": item.name, "shape": _dims(item), "dtype": _dtype_name(item)}
        for item in graph.output
    ]

    has_dynamic_axes = any(
        (not item["shape"]) or any(dim is None for dim in item["shape"])
        for item in (inputs + outputs)
    )
    max_inter_mb = _max_intermediate_tensor_mb(graph, init_names, shapes, dtypes)
    compute_profile = _build_compute_profile(flops_breakdown, initializer_bytes)
    topology, motifs = _analyze_topology_and_motifs(graph, op_counts, init_names, shapes)

    return {
        "op_counts": dict(sorted(op_counts.items())),
        "node_count": len(graph.node),
        "initializer_count": len(graph.initializer),
        "param_count": param_count,
        "initializer_bytes": initializer_bytes,
        "estimated_flops": estimated_flops,
        "estimated_macs": estimated_macs,
        "estimated_gflops": estimated_gflops,
        "inputs": inputs,
        "outputs": outputs,
        "has_dynamic_axes": has_dynamic_axes,
        "max_intermediate_tensor_mb": max_inter_mb,
        "compute_profile": compute_profile,
        "topology": topology,
        "motifs": motifs,
        "opset": loaded.opset,
        "ir_version": loaded.ir_version,
        "producer": loaded.model.producer_name,
    }


def _is_depthwise_conv(
    node: onnx.NodeProto,
    cout: int,
    cin_per_group: int,
    shapes: dict[str, list[int | None]],
) -> bool:
    """True for depthwise Conv (group > 1, cin_per_group == 1, cout >= group, cout % group == 0, and cin == group)."""
    group = _attr_int(node, "group", 1)
    if group <= 1 or cin_per_group != 1 or cout < group or (cout % group != 0):
        return False
    if node.input:
        x_shape = shapes.get(node.input[0])
        if x_shape and len(x_shape) >= 2 and x_shape[1] is not None:
            return int(x_shape[1]) == group
    return True


def _estimate_flops_breakdown(
    graph: onnx.GraphProto,
    op_counts: Counter[str],
    inits: dict[str, Any] | None = None,
    shapes: dict[str, list[int | None]] | None = None,
) -> dict[str, Any]:
    if inits is None:
        inits = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    if shapes is None:
        shapes, _ = _collect_tensor_meta(graph, inits)

    standard_conv_flops = 0
    depthwise_conv_flops = 0
    matmul_gemm_flops = 0
    elemwise_pool_flops = 0
    other_supported_flops = 0
    unknown_shape_op_count = 0
    unsupported_op_count = 0
    known = False

    for node in graph.node:
        op = node.op_type
        out_shape = _resolved_shape(node.output[0], shapes) if node.output else None

        if op == "Conv":
            if len(node.input) >= 2 and node.input[1] in inits:
                weight = inits[node.input[1]]
                w_shape = weight.shape
                cout, cin_per_group = int(w_shape[0]), int(w_shape[1])
                kernel_spatial = math.prod(int(x) for x in w_shape[2:]) if len(w_shape) > 2 else 1
                if out_shape and len(out_shape) >= 3:
                    batch = out_shape[0]
                    out_spatial = math.prod(out_shape[2:])
                    bias_flops = (batch * cout * out_spatial) if len(node.input) >= 3 else 0
                    node_flops = 2 * batch * cout * out_spatial * cin_per_group * kernel_spatial + bias_flops
                    if _is_depthwise_conv(node, cout, cin_per_group, shapes):
                        depthwise_conv_flops += node_flops
                    else:
                        standard_conv_flops += node_flops
                    known = True
                else:
                    unknown_shape_op_count += 1
            else:
                unknown_shape_op_count += 1

        elif op == "Gemm":
            if len(node.input) >= 2:
                a_shape = _resolved_shape(node.input[0], shapes)
                b_shape = _resolved_shape(node.input[1], shapes)
                trans_a = _attr_int(node, "transA", 0)
                trans_b = _attr_int(node, "transB", 0)
                if a_shape and b_shape and len(a_shape) == 2 and len(b_shape) == 2:
                    m = a_shape[1] if trans_a else a_shape[0]
                    k = a_shape[0] if trans_a else a_shape[1]
                    n = b_shape[0] if trans_b else b_shape[1]
                    bias_flops = (m * n) if len(node.input) >= 3 else 0
                    matmul_gemm_flops += 2 * m * n * k + bias_flops
                    known = True
                elif node.input[1] in inits:
                    w_shape = inits[node.input[1]].shape
                    n, k = (int(w_shape[0]), int(w_shape[1])) if trans_b else (int(w_shape[1]), int(w_shape[0]))
                    matmul_gemm_flops += 2 * n * k
                    known = True
                else:
                    unknown_shape_op_count += 1
            else:
                unknown_shape_op_count += 1

        elif op == "MatMul":
            if len(node.input) >= 2:
                a_shape = _resolved_shape(node.input[0], shapes)
                b_shape = _resolved_shape(node.input[1], shapes)
                if a_shape and b_shape and len(a_shape) >= 2 and len(b_shape) >= 2:
                    batch_dims = math.prod(out_shape[:-2]) if out_shape and len(out_shape) > 2 else 1
                    m = a_shape[-2]
                    k = a_shape[-1]
                    n = b_shape[-1]
                    matmul_gemm_flops += 2 * batch_dims * m * k * n
                    known = True
                else:
                    unknown_shape_op_count += 1
            else:
                unknown_shape_op_count += 1

        elif op == "BatchNormalization":
            if out_shape:
                elemwise_pool_flops += 4 * math.prod(out_shape)
                known = True
            else:
                unknown_shape_op_count += 1

        elif op in {"MaxPool", "AveragePool"}:
            if out_shape:
                k_shape = _attr_ints(node, "kernel_shape")
                k_area = math.prod(k_shape) if k_shape else 1
                elemwise_pool_flops += math.prod(out_shape) * k_area
                known = True
            else:
                unknown_shape_op_count += 1

        elif op == "GlobalAveragePool":
            in_shape = _resolved_shape(node.input[0], shapes) if node.input else None
            if in_shape:
                elemwise_pool_flops += math.prod(in_shape)
                known = True
            else:
                unknown_shape_op_count += 1

        elif op in {"Relu", "LeakyRelu", "Sigmoid", "Tanh", "Silu", "Clip", "Add", "Sub", "Mul", "Div"}:
            if out_shape:
                elemwise_pool_flops += math.prod(out_shape)
                known = True
            else:
                unknown_shape_op_count += 1

        elif op == "Softmax":
            if out_shape:
                other_supported_flops += 5 * math.prod(out_shape)
                known = True
            else:
                unknown_shape_op_count += 1

        else:
            unsupported_op_count += 1

    total = (
        standard_conv_flops
        + depthwise_conv_flops
        + matmul_gemm_flops
        + elemwise_pool_flops
        + other_supported_flops
    )
    total_flops: int | None = None if (not known and op_counts) else total
    return {
        "total_flops": total_flops,
        "standard_conv_flops": standard_conv_flops,
        "depthwise_conv_flops": depthwise_conv_flops,
        "matmul_gemm_flops": matmul_gemm_flops,
        "elemwise_pool_flops": elemwise_pool_flops,
        "other_supported_flops": other_supported_flops,
        "unknown_shape_op_count": unknown_shape_op_count,
        "unsupported_op_count": unsupported_op_count,
    }


def _estimate_flops(
    graph: onnx.GraphProto,
    op_counts: Counter[str],
    inits: dict[str, object] | None = None,
) -> int | None:
    """Shape-aware static FLOPs estimate across standard CNN, MLP, and Transformer ops."""
    return _estimate_flops_breakdown(graph, op_counts, inits)["total_flops"]


def _build_compute_profile(
    breakdown: dict[str, Any],
    initializer_bytes: int,
) -> dict[str, Any]:
    total = breakdown["total_flops"]
    if total is None or total <= 0:
        return {
            "standard_conv_flops_pct": None,
            "depthwise_conv_flops_pct": None,
            "matmul_gemm_flops_pct": None,
            "elemwise_pool_flops_pct": None,
            "other_supported_flops_pct": None,
            "flops_per_weight_byte": None,
            "unknown_shape_op_count": int(breakdown["unknown_shape_op_count"]),
            "unsupported_op_count": int(breakdown["unsupported_op_count"]),
        }

    def pct(val: int) -> float:
        return round((100.0 * val) / total, 2)

    ratio = round(float(total) / float(initializer_bytes), 2) if initializer_bytes > 0 else None
    return {
        "standard_conv_flops_pct": pct(int(breakdown["standard_conv_flops"])),
        "depthwise_conv_flops_pct": pct(int(breakdown["depthwise_conv_flops"])),
        "matmul_gemm_flops_pct": pct(int(breakdown["matmul_gemm_flops"])),
        "elemwise_pool_flops_pct": pct(int(breakdown["elemwise_pool_flops"])),
        "other_supported_flops_pct": pct(int(breakdown["other_supported_flops"])),
        "flops_per_weight_byte": ratio,
        "unknown_shape_op_count": int(breakdown["unknown_shape_op_count"]),
        "unsupported_op_count": int(breakdown["unsupported_op_count"]),
    }


def _max_intermediate_tensor_mb(
    graph: onnx.GraphProto,
    init_names: set[str],
    shapes: dict[str, list[int | None]],
    dtypes: dict[str, str],
) -> float | None:
    """Maximum static size in MB of a single intermediate value_info tensor (not peak activation liveness)."""
    input_names = {vi.name for vi in graph.input}
    output_names = {vi.name for vi in graph.output}
    intermediate_names: set[str] = set()
    for node in graph.node:
        for out_name in node.output:
            if out_name and out_name not in init_names and out_name not in input_names and out_name not in output_names:
                intermediate_names.add(out_name)
    for vi in graph.value_info:
        if vi.name and vi.name not in init_names and vi.name not in input_names and vi.name not in output_names:
            intermediate_names.add(vi.name)

    max_bytes = 0
    found_known = False
    for name in intermediate_names:
        dims = shapes.get(name)
        if not dims or any(d is None or d <= 0 for d in dims):
            continue
        elem_size = _ELEM_BYTES.get(dtypes.get(name, "float"), 4)
        nbytes = math.prod(int(d) for d in dims if d is not None) * elem_size
        if nbytes > max_bytes:
            max_bytes = nbytes
        found_known = True

    if not found_known:
        return None
    return round(max_bytes / (1024.0 * 1024.0), 4)


def _analyze_topology_and_motifs(
    graph: onnx.GraphProto,
    op_counts: Counter[str],
    init_names: set[str],
    shapes: dict[str, list[int | None]],
) -> tuple[dict[str, int], dict[str, Any]]:
    """Single-pass DAG producer/consumer index for topology and 1-hop/2-hop motifs."""
    nodes = list(graph.node)
    producer_of: dict[str, int] = {}
    consumers_of: dict[str, list[int]] = {}

    for idx, node in enumerate(nodes):
        for out_name in node.output:
            if out_name:
                producer_of[out_name] = idx
        for in_name in set(node.input):
            if in_name:
                consumers_of.setdefault(in_name, []).append(idx)

    # Non-initializer tensors (graph inputs + intermediate node outputs) consumed by >= 2 distinct nodes
    multi_consumer_tensors = sum(
        1
        for tensor_name, c_list in consumers_of.items()
        if tensor_name not in init_names and len(c_list) >= 2
    )
    merge_node_count = sum(1 for node in nodes if node.op_type in _MERGE_OPS)

    # Topological level assignment to measure max_parallel_width (maximum nodes in the same DAG level)
    indegree = [0] * len(nodes)
    adj: list[list[int]] = [[] for _ in range(len(nodes))]
    for tensor_name, p_idx in producer_of.items():
        if tensor_name in init_names:
            continue
        for c_idx in consumers_of.get(tensor_name, ()):
            if c_idx != p_idx:
                adj[p_idx].append(c_idx)
                indegree[c_idx] += 1

    level = [0] * len(nodes)
    queue = [i for i, deg in enumerate(indegree) if deg == 0]
    visited = 0
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        visited += 1
        for v in adj[u]:
            if level[u] + 1 > level[v]:
                level[v] = level[u] + 1
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)

    if not nodes:
        max_parallel_width = 0
    elif visited == len(nodes):
        level_counts = Counter(level)
        max_parallel_width = max(level_counts.values())
    else:
        max_parallel_width = 1

    # Motifs via actual tensor adjacency
    conv_bn_adjacent = 0
    conv_activation_adjacent = 0
    matmul_softmax_adjacent = 0
    depthwise_conv_count = 0

    for node in nodes:
        op = node.op_type
        if op == "Conv":
            group = _attr_int(node, "group", 1)
            if group > 1 and len(node.input) >= 2:
                w_shape = shapes.get(node.input[1])
                if w_shape and len(w_shape) >= 2 and w_shape[0] is not None and w_shape[1] is not None:
                    if _is_depthwise_conv(node, int(w_shape[0]), int(w_shape[1]), shapes):
                        depthwise_conv_count += 1

            out_name = node.output[0] if node.output else ""
            if not out_name:
                continue
            direct_consumers = [nodes[c] for c in consumers_of.get(out_name, ())]
            has_bn = any(c.op_type == "BatchNormalization" for c in direct_consumers)
            if has_bn:
                conv_bn_adjacent += 1
            has_act = any(c.op_type in _ACTIVATION_OPS for c in direct_consumers)
            if not has_act and has_bn:
                for c in direct_consumers:
                    if c.op_type == "BatchNormalization" and c.output:
                        bn_consumers = [nodes[k] for k in consumers_of.get(c.output[0], ())]
                        if any(bc.op_type in _ACTIVATION_OPS for bc in bn_consumers):
                            has_act = True
                            break
            if has_act:
                conv_activation_adjacent += 1

        elif op == "MatMul":
            out_name = node.output[0] if node.output else ""
            if not out_name:
                continue
            # BFS up to 3 hops through attention scaling/masking ops to reach Softmax
            frontier = [out_name]
            matched_softmax = False
            for _hop in range(3):
                next_frontier: list[str] = []
                for t_name in frontier:
                    for c_idx in consumers_of.get(t_name, ()):
                        c_node = nodes[c_idx]
                        if c_node.op_type == "Softmax":
                            matched_softmax = True
                            break
                        if c_node.op_type in _ATTN_BRIDGE_OPS and c_node.output:
                            next_frontier.extend(o for o in c_node.output if o)
                    if matched_softmax:
                        break
                if matched_softmax or not next_frontier:
                    break
                frontier = next_frontier
            if matched_softmax:
                matmul_softmax_adjacent += 1

    quant_sensitive_ops = {
        op_name: int(op_counts[op_name])
        for op_name in _QUANT_SENSITIVE_OPS
        if op_counts.get(op_name, 0) > 0
    }

    topology = {
        "multi_consumer_tensors": multi_consumer_tensors,
        "merge_node_count": merge_node_count,
        "max_parallel_width": max_parallel_width,
    }
    motifs: dict[str, Any] = {
        "conv_bn_adjacent": conv_bn_adjacent,
        "conv_activation_adjacent": conv_activation_adjacent,
        "matmul_softmax_adjacent": matmul_softmax_adjacent,
        "depthwise_conv_count": depthwise_conv_count,
        "quant_sensitive_ops": quant_sensitive_ops,
    }
    return topology, motifs
