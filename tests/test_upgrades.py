from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from compiler.errors import DimensionalContractError
from compiler.evaluation.baselines import compute_regret
from compiler.evaluation.fidelity import compare_outputs, evaluate_top1_agreement
from compiler.graph.contracts import verify_dimensional_contracts
from compiler.graph.graph_analyzer import analyze_graph
from compiler.graph.graph_loader import load_graph, load_graph_bytes
from compiler.graph.graph_summary import GraphSummary, summarize_graph
from compiler.llm.llm_client import MockLlmClient, _extract_json_object
from compiler.llm.prompts import format_history_feedback, probe_hardware_summary, user_prompt
from compiler.llm.recommendation_engine import recommend_strategy
from compiler.optimization.quantizer import quantize_model_bytes
from compiler.pipeline import compile_and_benchmark
from compiler.schema_validate import SchemaError, validate_llm_proposal
from compiler.strategies import (
    enumerate_strategy_space,
    strategy_from_config,
    validate_strategy_config,
)


def test_shape_aware_flops_on_tiny_cnn(tiny_path) -> None:
    stats = analyze_graph(load_graph(tiny_path))
    assert stats["estimated_flops"] is not None
    assert stats["estimated_flops"] >= 5632
    assert stats["estimated_macs"] == stats["estimated_flops"] // 2


def test_dimensional_contracts_pass_and_catch_k16(tiny_path, broken_k16_path) -> None:
    report = verify_dimensional_contracts(load_graph(tiny_path).model)
    assert report["passed"] is True
    assert report["checked_count"] >= 2

    broken_model = load_graph(broken_k16_path, check=False).model
    with pytest.raises(DimensionalContractError):
        verify_dimensional_contracts(broken_model)


def test_multidim_strategy_space_and_schema() -> None:
    space = enumerate_strategy_space(include_int8_static=True)
    # 2 EPs * 4 opts * 3 precisions * 2 modes * 4 intra * 2 inter * 2 mem = 768
    assert len(space) == 768

    cfg = {
        "execution_provider": "CPUExecutionProvider",
        "graph_optimization_level": "extended",
        "precision": "int8_dynamic",
        "execution_mode": "sequential",
        "intra_op_num_threads": 4,
        "inter_op_num_threads": 1,
        "enable_mem_pattern": True,
    }
    validate_strategy_config(cfg)
    strat = strategy_from_config("ort_extended", cfg)
    assert strat.precision == "int8_dynamic"
    assert strat.intra_op_num_threads == 4

    payload = {
        "strategy": "ort_extended",
        "config": cfg,
        "rationale": "INT8 dynamic + 4 threads fits ARM64 CPU",
        "source": "unit-test",
    }
    validate_llm_proposal(payload)

    bad_cfg = dict(cfg, intra_op_num_threads=99)
    with pytest.raises(SchemaError):
        validate_llm_proposal(dict(payload, config=bad_cfg))


def test_recommendation_deterministic_fallback(tiny_path) -> None:
    summary = summarize_graph(load_graph(tiny_path))
    bad_client = MockLlmClient(
        {"strategy": "hallucinated_pass", "rationale": "bad", "source": "mock"}
    )
    rec = recommend_strategy(summary, client=bad_client, fallback_on_error=True)
    assert rec.fallback_triggered is True
    assert rec.strategy.name == "baseline"
    assert rec.rejection_reason is not None


def test_quantize_dynamic_and_fidelity(tiny_path, tmp_path) -> None:
    raw = tiny_path.read_bytes()
    q_bytes = quantize_model_bytes(raw, "int8_dynamic")
    assert len(q_bytes) > 0

    cfg = {
        "execution_provider": "CPUExecutionProvider",
        "graph_optimization_level": "extended",
        "precision": "int8_dynamic",
        "execution_mode": "sequential",
        "intra_op_num_threads": 2,
        "inter_op_num_threads": 1,
        "enable_mem_pattern": True,
    }
    strat = strategy_from_config("ort_extended", cfg)
    rec = compile_and_benchmark(
        tiny_path,
        strategy_obj=strat,
        check_fidelity=True,
        warmup=1,
        iters=3,
        results_dir=tmp_path / "results",
    )
    assert rec["compile"]["ok"] is True
    assert rec["fidelity"]["cosine_similarity"] >= 0.90
    assert rec["benchmark"]["latency_ms"]["p99"] > 0


def test_fidelity_helpers_and_prompt_history(tiny_path) -> None:
    a = [np.array([[1.0, 2.0, 0.5]], dtype=np.float32)]
    b = [np.array([[1.0, 2.1, 0.5]], dtype=np.float32)]
    metrics = compare_outputs(a, b)
    assert metrics["max_abs_error"] == pytest.approx(0.1, abs=1e-5)
    assert metrics["cosine_similarity"] > 0.99
    assert evaluate_top1_agreement(a, b) == 1.0

    summary = summarize_graph(load_graph(tiny_path))
    prompt = user_prompt(
        summary,
        history_feedback=[
            {
                "strategy": {"strategy": "ort_all", "config": {"precision": "fp32"}},
                "compile": {"ok": True},
                "benchmark": {"latency_ms": {"mean": 66.2, "p95": 81.0}},
                "fidelity": {"cosine_similarity": 1.0},
            }
        ],
    )
    assert "closed-loop context" in prompt.lower()
    assert "66.2" in prompt


def test_extract_json_and_regret_math() -> None:
    parsed = _extract_json_object('```json\n{"strategy": "ort_all", "rationale": "ok", "source": "x"}\n```')
    assert parsed["strategy"] == "ort_all"
    assert compute_regret(12.0, 10.0) == pytest.approx(0.2)


def test_graph_summary_backward_compatibility_and_prompt_dict(tiny_path) -> None:
    summary = summarize_graph(load_graph(tiny_path))
    full_dict = summary.to_dict()
    for legacy_key in (
        "source",
        "sha256",
        "opset",
        "ir_version",
        "producer",
        "node_count",
        "op_counts",
        "param_count",
        "initializer_bytes",
        "estimated_flops",
        "inputs",
        "outputs",
        "notes",
    ):
        assert legacy_key in full_dict

    p_dict = summary.prompt_dict()
    assert p_dict["schema"] == "GraphContext"
    assert p_dict["model"]["name"] == "tiny_cnn.onnx"
    assert "sha256" not in p_dict
    assert "sha256" not in p_dict["model"]
    assert "ir_version" not in p_dict["model"]
    assert "producer" not in p_dict["model"]
    assert "/" not in p_dict["model"]["name"]
    assert p_dict["io"]["has_dynamic_axes"] is False
    assert p_dict["io"]["max_intermediate_tensor_mb"] is not None
    assert p_dict["io"]["max_intermediate_tensor_mb"] > 0


def test_top10_operator_truncation_and_other_ops(tiny_path) -> None:
    loaded = load_graph(tiny_path)
    base = summarize_graph(loaded)
    many_ops = {f"Op_{i:02d}": (20 - i) for i in range(14)}
    custom = GraphSummary(
        source=base.source,
        sha256=base.sha256,
        opset=base.opset,
        ir_version=base.ir_version,
        producer=base.producer,
        node_count=sum(many_ops.values()),
        op_counts=many_ops,
        param_count=base.param_count,
        initializer_bytes=base.initializer_bytes,
        estimated_flops=base.estimated_flops,
        inputs=base.inputs,
        outputs=base.outputs,
        notes=base.notes,
    )
    p_dict = custom.prompt_dict()
    top_ops = p_dict["op_counts_top10"]
    assert len(top_ops) == 11  # 10 top ops + _other_ops
    assert "_other_ops" in top_ops
    assert top_ops["_other_ops"] == sum(20 - i for i in range(10, 14))
    assert list(top_ops.keys())[:3] == ["Op_00", "Op_01", "Op_02"]


def test_flop_category_accounting_sum_matches_total(tiny_path) -> None:
    stats = analyze_graph(load_graph(tiny_path))
    prof = stats["compute_profile"]
    assert isinstance(prof, dict)
    pct_sum = (
        prof["standard_conv_flops_pct"]
        + prof["depthwise_conv_flops_pct"]
        + prof["matmul_gemm_flops_pct"]
        + prof["elemwise_pool_flops_pct"]
        + prof["other_supported_flops_pct"]
    )
    assert pct_sum == pytest.approx(100.0, abs=0.05)
    assert prof["standard_conv_flops_pct"] > 70.0
    assert prof["depthwise_conv_flops_pct"] == 0.0
    assert prof["matmul_gemm_flops_pct"] > 10.0
    assert prof["flops_per_weight_byte"] == pytest.approx(6408.0 / 2240.0, abs=0.02)


def _make_loaded(model: onnx.ModelProto, name: str = "test.onnx"):
    onnx.checker.check_model(model)
    return load_graph_bytes(model.SerializeToString(), source=name, check=True)


def test_standard_vs_depthwise_vs_grouped_conv_classification() -> None:
    rng = np.random.default_rng(0)
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 8, 8])

    # 1) Depthwise Conv with channel multiplier 2: Cin=4, group=4, Cout=8 -> W shape [8, 1, 3, 3]
    dw_w = numpy_helper.from_array(rng.standard_normal((8, 1, 3, 3), dtype=np.float32), name="dw_w")
    # 2) Grouped (non-depthwise) Conv: Cin=8, group=2, Cout=8 -> W shape [8, 4, 1, 1]
    grp_w = numpy_helper.from_array(rng.standard_normal((8, 4, 1, 1), dtype=np.float32), name="grp_w")

    nodes = [
        helper.make_node("Conv", ["x", "dw_w"], ["h"], group=4, kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Conv", ["h", "grp_w"], ["y"], group=2, kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(nodes, "dw_vs_grp", [x_info], [y_info], [dw_w, grp_w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)

    stats = analyze_graph(_make_loaded(model, "dw_vs_grp.onnx"))
    motifs = stats["motifs"]
    prof = stats["compute_profile"]
    assert motifs["depthwise_conv_count"] == 1
    assert prof["depthwise_conv_flops_pct"] > 0.0
    assert prof["standard_conv_flops_pct"] > 0.0
    assert prof["depthwise_conv_flops_pct"] + prof["standard_conv_flops_pct"] == pytest.approx(100.0, abs=0.05)


def test_conv_bn_and_conv_activation_adjacency_motifs() -> None:
    rng = np.random.default_rng(1)
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])

    w1 = numpy_helper.from_array(rng.standard_normal((4, 4, 3, 3), dtype=np.float32), name="w1")
    w2 = numpy_helper.from_array(rng.standard_normal((4, 4, 3, 3), dtype=np.float32), name="w2")
    scale = numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="scale")
    bias = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="bias")
    mean = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="mean")
    var = numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="var")

    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["c1", "scale", "bias", "mean", "var"], ["bn1"]),
        helper.make_node("Relu", ["bn1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Sigmoid", ["c2"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "conv_bn_act", [x_info], [y_info], [w1, w2, scale, bias, mean, var])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)

    stats = analyze_graph(_make_loaded(model, "conv_bn_act.onnx"))
    motifs = stats["motifs"]
    assert motifs["conv_bn_adjacent"] == 1
    assert motifs["conv_activation_adjacent"] == 2
    assert motifs["quant_sensitive_ops"]["Sigmoid"] == 1


def test_matmul_softmax_attention_motif_detection() -> None:
    q_info = helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 4, 16, 8])
    k_info = helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, 4, 8, 16])
    v_info = helper.make_tensor_value_info("v", TensorProto.FLOAT, [1, 4, 16, 8])
    out_info = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 16, 8])
    scale = numpy_helper.from_array(np.array([2.8284], dtype=np.float32), name="scale")

    nodes = [
        helper.make_node("MatMul", ["q", "k"], ["qk"]),
        helper.make_node("Div", ["qk", "scale"], ["qk_scaled"]),
        helper.make_node("Softmax", ["qk_scaled"], ["attn"], axis=-1),
        helper.make_node("MatMul", ["attn", "v"], ["out"]),
    ]
    graph = helper.make_graph(nodes, "attn_block", [q_info, k_info, v_info], [out_info], [scale])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)

    summary = summarize_graph(_make_loaded(model, "attn_block.onnx"))
    assert summary.motifs["matmul_softmax_adjacent"] == 1
    assert summary.motifs["quant_sensitive_ops"]["Softmax"] == 1
    assert any("MatMul->Softmax attention motif detected" in n for n in summary.notes)


def test_multi_consumer_tensors_and_parallel_dag_width() -> None:
    rng = np.random.default_rng(2)
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])
    w1 = numpy_helper.from_array(rng.standard_normal((4, 4, 1, 1), dtype=np.float32), name="w1")
    w2 = numpy_helper.from_array(rng.standard_normal((4, 4, 1, 1), dtype=np.float32), name="w2")

    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["b1"], kernel_shape=[1, 1]),
        helper.make_node("Conv", ["x", "w2"], ["b2"], kernel_shape=[1, 1]),
        helper.make_node("Add", ["b1", "b2"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "fork_join", [x_info], [y_info], [w1, w2])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)

    stats = analyze_graph(_make_loaded(model, "fork_join.onnx"))
    topo = stats["topology"]
    assert topo["multi_consumer_tensors"] == 1
    assert topo["merge_node_count"] == 1
    assert topo["max_parallel_width"] == 2


def test_dynamic_dimensions_and_intermediate_tensor_size() -> None:
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, 64, 64])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 3, 64, 64])
    node = helper.make_node("Relu", ["x"], ["y"])
    graph = helper.make_graph([node], "dyn_graph", [x_info], [y_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)

    summary = summarize_graph(_make_loaded(model, "dyn_graph.onnx"))
    assert summary.has_dynamic_axes is True
    assert summary.max_intermediate_tensor_mb is None
    assert any("dynamic or unknown tensor dimensions present" in n for n in summary.notes)


def test_empty_and_malformed_graph_safe_handling(broken_k16_path) -> None:
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    empty_graph = helper.make_graph([], "empty", [x_info], [y_info])
    empty_model = helper.make_model(empty_graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    loaded_empty = load_graph_bytes(empty_model.SerializeToString(), source="empty.onnx", check=False)
    empty_summary = summarize_graph(loaded_empty)
    assert empty_summary.node_count == 0
    assert empty_summary.estimated_flops == 0
    assert empty_summary.compute_profile["standard_conv_flops_pct"] is None
    assert empty_summary.topology["max_parallel_width"] == 0

    broken_loaded = load_graph(broken_k16_path, check=False)
    broken_summary = summarize_graph(broken_loaded)
    assert broken_summary.node_count == 5
    assert broken_summary.prompt_dict()["schema"] == "GraphContext"


def test_bounded_history_deduplication_and_best_plus_recent_selection() -> None:
    def _rec(intra: int, p95: float, sha: str = "sha_target") -> dict:
        return {
            "model": {"sha256": sha},
            "strategy": {
                "strategy": "ort_extended",
                "config": {"intra_op_num_threads": intra, "precision": "fp32"},
            },
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": p95 * 0.9, "p95": p95}},
            "fidelity": {"cosine_similarity": 1.0},
        }

    records = [
        _rec(1, 50.0),
        _rec(1, 48.0),
        _rec(2, 12.0),
        _rec(4, 15.0),
        _rec(8, 90.0),
        {"model": {"sha256": "sha_target"}, "strategy": {"strategy": "ort_all", "config": {"intra_op_num_threads": 4, "precision": "int8_dynamic"}}, "compile": {"ok": True}, "benchmark": {"latency_ms": {"mean": 70.0, "p95": 80.0}}, "fidelity": {"cosine_similarity": 0.99}},
        {"model": {"sha256": "sha_target"}, "strategy": {"strategy": "baseline", "config": {"intra_op_num_threads": 2, "precision": "int8_dynamic"}}, "compile": {"ok": True}, "benchmark": {"latency_ms": {"mean": 75.0, "p95": 85.0}}, "fidelity": {"cosine_similarity": 0.99}},
    ]
    text = format_history_feedback(records, limit=4, model_sha256="sha_target")
    bullet_lines = [line for line in text.splitlines() if line.startswith("- strategy=")]
    assert len(bullet_lines) == 4
    assert "p95_ms=12.0" in text
    assert "p95_ms=15.0" in text
    assert "p95_ms=80.0" in text
    assert "p95_ms=85.0" in text
    assert "2 additional unique historical configuration(s) omitted" in text


def test_history_model_sha256_identity_filtering(tiny_path) -> None:
    summary = summarize_graph(load_graph(tiny_path))
    records = [
        {
            "model": {"sha256": "different_model_sha"},
            "strategy": {"strategy": "ort_all", "config": {"precision": "fp32"}},
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": 999.0, "p95": 999.0}},
        },
        {
            "model": {"sha256": summary.sha256},
            "strategy": {"strategy": "ort_extended", "config": {"precision": "fp32"}},
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": 1.23, "p95": 1.45}},
        },
    ]
    prompt = user_prompt(summary, history_feedback=records)
    assert "999.0" not in prompt
    assert "1.45" in prompt


def test_compact_prompt_budget_and_hardware_probe(tiny_path) -> None:
    summary = summarize_graph(load_graph(tiny_path))
    hw = probe_hardware_summary()
    assert "logical_cores=" in hw
    assert "installed_eps=" in hw

    prompt = user_prompt(summary)
    assert '"schema":"GraphContext"' in prompt
    assert summary.sha256 not in prompt
    assert len(prompt) < 2800


def test_unknown_conv_spatial_dims_not_fabricated() -> None:
    x_unk = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, "H", "W"])
    y_unk = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, "H", "W"])
    w_unk = numpy_helper.from_array(np.zeros((8, 3, 3, 3), dtype=np.float32), name="w")
    node = helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    model = helper.make_model(
        helper.make_graph([node], "conv_unk", [x_unk], [y_unk], [w_unk]),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    stats = analyze_graph(_make_loaded(model, "conv_unk.onnx"))
    assert stats["estimated_flops"] is None
    assert stats["compute_profile"]["unknown_shape_op_count"] == 1


def test_prompt_budget_report_normal_and_oversized(tiny_path) -> None:
    from compiler.llm.prompts import build_prompt_report

    summary = summarize_graph(load_graph(tiny_path))
    normal = build_prompt_report(summary, max_chars=3200)
    assert normal["budget_satisfied"] is True
    assert normal["overflow_chars"] == 0
    assert normal["char_count"] == len(normal["prompt"])

    oversized = build_prompt_report(summary, max_chars=500)
    assert oversized["budget_satisfied"] is False
    assert oversized["overflow_chars"] == oversized["char_count"] - 500
    assert '"schema":"GraphContext"' in oversized["prompt"]


def test_eliminate_nop_nodes_and_fuse_bn_into_conv_numerical_equivalence() -> None:
    from compiler.optimization.passes import apply_pass
    from nnc.backends.ort_cpu import OrtCpuBackend

    rng = np.random.default_rng(42)
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])

    w = numpy_helper.from_array(rng.standard_normal((4, 4, 3, 3), dtype=np.float32), name="w")
    b = numpy_helper.from_array(rng.standard_normal((4,), dtype=np.float32), name="b")
    scale = numpy_helper.from_array(np.array([1.5, 0.8, 1.2, 2.0], dtype=np.float32), name="scale")
    bias = numpy_helper.from_array(np.array([0.1, -0.2, 0.05, 0.3], dtype=np.float32), name="bias")
    mean = numpy_helper.from_array(np.array([0.5, -0.1, 0.2, 0.0], dtype=np.float32), name="mean")
    var = numpy_helper.from_array(np.array([0.25, 1.0, 0.5, 2.0], dtype=np.float32), name="var")

    nodes = [
        helper.make_node("Identity", ["x"], ["x_id"]),
        helper.make_node("Conv", ["x_id", "w", "b"], ["conv_out"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["conv_out", "scale", "bias", "mean", "var"], ["bn_out"], epsilon=1e-5),
        helper.make_node("Relu", ["bn_out"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "conv_bn_nop", [x_info], [y_info], [w, b, scale, bias, mean, var])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)

    after_nop = apply_pass("eliminate_nop_nodes", model)
    assert all(n.op_type != "Identity" for n in after_nop.graph.node)

    fused = apply_pass("fuse_bn_into_conv", after_nop)
    assert [n.op_type for n in fused.graph.node] == ["Conv", "Relu"]

    backend = OrtCpuBackend()
    ref_sess = backend.compile(model.SerializeToString(), graph_opt="disable")
    fused_sess = backend.compile(fused.SerializeToString(), graph_opt="disable")

    feed = {"x": rng.standard_normal((1, 4, 8, 8), dtype=np.float32)}
    ref_out = backend.infer(ref_sess, feed)[0]
    fused_out = backend.infer(fused_sess, feed)[0]
    assert np.allclose(ref_out, fused_out, atol=1e-5)


def test_exclude_sensitive_quant_nodes_pass_and_detector() -> None:
    from compiler.optimization.passes import apply_pass, find_sensitive_quant_nodes

    q_info = helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 4, 8, 8])
    k_info = helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, 4, 8, 8])
    out_info = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 8, 8])

    nodes = [
        helper.make_node("MatMul", ["q", "k"], ["qk"], name="attn_matmul_qk"),
        helper.make_node("Softmax", ["qk"], ["attn"], axis=-1, name="attn_softmax"),
        helper.make_node("Sigmoid", ["attn"], ["out"], name="head_sigmoid"),
    ]
    graph = helper.make_graph(nodes, "sens_graph", [q_info, k_info], [out_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)

    tagged = apply_pass("exclude_sensitive_quant_nodes", model)
    assert any(p.key == "nnc_exclude_sensitive_quant" and p.value == "true" for p in tagged.metadata_props)

    excluded = find_sensitive_quant_nodes(tagged)
    assert "attn_matmul_qk" in excluded
    assert "attn_softmax" in excluded
    assert "head_sigmoid" in excluded


def test_schema_and_recommendation_accept_allowlisted_passes(tiny_path) -> None:
    cfg = {
        "execution_provider": "CPUExecutionProvider",
        "graph_optimization_level": "disable",
        "precision": "fp32",
        "execution_mode": "sequential",
        "intra_op_num_threads": 2,
        "inter_op_num_threads": 1,
        "enable_mem_pattern": True,
    }
    proposal_dict = {
        "strategy": "baseline",
        "passes": ["onnx_shape_infer", "eliminate_nop_nodes", "fuse_bn_into_conv"],
        "config": cfg,
        "rationale": "Fuse BN into Conv while keeping ORT layout transforms disabled.",
        "source": "unit-test",
    }
    validate_llm_proposal(proposal_dict)

    summary = summarize_graph(load_graph(tiny_path))
    rec = recommend_strategy(summary, client=MockLlmClient(proposal_dict))
    assert rec.strategy.passes == ("onnx_shape_infer", "eliminate_nop_nodes", "fuse_bn_into_conv")
    assert rec.to_dict()["passes"] == ["onnx_shape_infer", "eliminate_nop_nodes", "fuse_bn_into_conv"]

    bad_proposal = dict(proposal_dict, passes=["invented_magic_pass"])
    with pytest.raises(SchemaError):
        validate_llm_proposal(bad_proposal)


def test_extract_json_strips_qwen3_think_blocks() -> None:
    from compiler.llm.llm_client import _extract_json_object

    raw = '<think>\nLet me analyze the depthwise conv ratio...\n</think>\n{"strategy":"ort_basic","rationale":"short","source":"qwen3"}'
    parsed = _extract_json_object(raw)
    assert parsed["strategy"] == "ort_basic"


def test_conv_with_bias_int8_dynamic_compiles_on_ort_cpu() -> None:
    # Verify that biased Conv nodes are excluded from dynamic INT8 so ORT CPU never crashes on ConvInteger.
    from nnc.backends.ort_cpu import OrtCpuBackend

    rng = np.random.default_rng(7)
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 4])
    patch_w = numpy_helper.from_array(rng.standard_normal((4, 3, 4, 4), dtype=np.float32), name="patch_w")
    patch_b = numpy_helper.from_array(rng.standard_normal((4,), dtype=np.float32), name="patch_b")
    proj_w = numpy_helper.from_array(rng.standard_normal((4, 4), dtype=np.float32), name="proj_w")
    shape_const = numpy_helper.from_array(np.array([1, 16, 4], dtype=np.int64), name="shape_const")

    nodes = [
        helper.make_node("Conv", ["x", "patch_w", "patch_b"], ["conv_out"], kernel_shape=[4, 4], strides=[4, 4], name="patch_conv"),
        helper.make_node("Reshape", ["conv_out", "shape_const"], ["tokens"], name="reshape_tokens"),
        helper.make_node("Softmax", ["tokens"], ["attn"], axis=-1, name="attn_softmax"),
        helper.make_node("MatMul", ["attn", "proj_w"], ["y"], name="proj_matmul"),
    ]
    graph = helper.make_graph(nodes, "mini_vit", [x_info], [y_info], [patch_w, patch_b, proj_w, shape_const])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)

    q_bytes = quantize_model_bytes(model.SerializeToString(), "int8_dynamic", exclude_sensitive_nodes=True)
    backend = OrtCpuBackend()
    compiled = backend.compile(q_bytes, graph_opt="extended")
    out = backend.infer(compiled, {"x": rng.standard_normal((1, 3, 16, 16), dtype=np.float32)})
    assert out[0].shape == (1, 16, 4)


def test_read_dotenv_var_handles_comments_and_spacing(tmp_path, monkeypatch) -> None:
    from compiler.llm.llm_client import _read_dotenv_var

    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nTEST_KEY = 'abc123'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TEST_KEY", raising=False)
    assert _read_dotenv_var("TEST_KEY") == "abc123"


def test_ensure_node_names_avoids_collisions() -> None:
    from compiler.optimization.quantizer import _ensure_node_names

    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    n0 = helper.make_node("Relu", ["x"], ["h0"], name="")
    n1 = helper.make_node("Relu", ["h0"], ["y"], name="Relu_0")
    model = helper.make_model(helper.make_graph([n0, n1], "dup_names", [x_info], [y_info]))
    assert _ensure_node_names(model) is True
    names = [n.name for n in model.graph.node]
    assert len(names) == len(set(names))


def test_prompt_dict_zero_notes_omits_notes(tiny_path) -> None:
    summary = summarize_graph(load_graph(tiny_path))
    d = summary.prompt_dict(max_notes=0)
    assert "notes" not in d
    assert "_omitted_notes" not in d


def test_compare_outputs_multi_and_edge_cases() -> None:
    from compiler.evaluation.fidelity import compare_outputs_multi

    ref = [
        [np.array([[1.0, 0.0]], dtype=np.float32)],
        [np.array([[0.0, 2.0]], dtype=np.float32)],
    ]
    cand = [
        [np.array([[1.0, 0.0]], dtype=np.float32)],
        [np.array([[0.0, 1.0]], dtype=np.float32)],
    ]
    res = compare_outputs_multi(ref, cand)
    assert res["samples"] == 2
    assert res["mean_cosine_similarity"] == pytest.approx(1.0)
    assert res["min_cosine_similarity"] == pytest.approx(1.0)
    assert res["mean_mae"] == pytest.approx(0.25)
    assert res["max_abs_error"] == pytest.approx(1.0)

    # Zero-norm equal -> cosine 1.0; zero-norm unequal -> cosine 0.0
    z_eq = compare_outputs_multi([[np.zeros((2,), dtype=np.float32)]], [[np.zeros((2,), dtype=np.float32)]])
    assert z_eq["cosine_similarity"] == 1.0
    z_ne = compare_outputs_multi([[np.zeros((2,), dtype=np.float32)]], [[np.ones((2,), dtype=np.float32)]])
    assert z_ne["cosine_similarity"] == 0.0

    # Empty, mismatched shapes, and non-finite must raise ValueError
    with pytest.raises(ValueError):
        compare_outputs_multi([[np.array([], dtype=np.float32)]], [[np.array([], dtype=np.float32)]])
    with pytest.raises(ValueError):
        compare_outputs_multi([[np.ones((2,), dtype=np.float32)]], [[np.ones((3,), dtype=np.float32)]])
    with pytest.raises(ValueError):
        compare_outputs_multi([[np.array([np.nan], dtype=np.float32)]], [[np.array([1.0], dtype=np.float32)]])


def test_evaluate_constraints_all_cases() -> None:
    from compiler.pipeline import evaluate_constraints

    ok_fid = {"min_cosine_similarity": 0.995, "cosine_similarity": 0.998}
    low_fid = {"min_cosine_similarity": 0.95, "cosine_similarity": 0.97}

    c_pass = evaluate_constraints(compile_ok=True, p95_latency_ms=20.0, fidelity=ok_fid, max_latency_ms=80.0, enforce_constraints=True)
    assert c_pass["ok"] is True and c_pass["violations"] == []

    c_low_fid = evaluate_constraints(compile_ok=True, p95_latency_ms=20.0, fidelity=low_fid, max_latency_ms=80.0, enforce_constraints=True)
    assert c_low_fid["ok"] is False and "min_cosine_similarity_not_met" in c_low_fid["violations"]

    c_slow = evaluate_constraints(compile_ok=True, p95_latency_ms=95.0, fidelity=ok_fid, max_latency_ms=80.0, enforce_constraints=True)
    assert c_slow["ok"] is False and "max_latency_ms_exceeded" in c_slow["violations"]

    c_no_fid = evaluate_constraints(compile_ok=True, p95_latency_ms=20.0, fidelity=None, fidelity_checked=True, max_latency_ms=80.0, enforce_constraints=True)
    assert c_no_fid["ok"] is False and "fidelity_unavailable" in c_no_fid["violations"]

    c_fail_comp = evaluate_constraints(compile_ok=False, p95_latency_ms=None, fidelity=None, max_latency_ms=80.0, enforce_constraints=True)
    assert c_fail_comp["ok"] is False
    assert {"compile_failed", "inference_unavailable", "fidelity_unavailable"}.issubset(set(c_fail_comp["violations"]))

    c_both_bad = evaluate_constraints(compile_ok=True, p95_latency_ms=100.0, fidelity=low_fid, max_latency_ms=80.0, enforce_constraints=True)
    assert c_both_bad["ok"] is False and len(c_both_bad["violations"]) == 2

    c_disabled = evaluate_constraints(compile_ok=True, p95_latency_ms=100.0, fidelity=low_fid, max_latency_ms=80.0, enforce_constraints=False)
    assert c_disabled["enforced"] is False and c_disabled["ok"] is None and c_disabled["violations"] == []


def test_history_feedback_violation_and_filtering() -> None:
    from compiler.llm.prompts import format_history_feedback

    records = [
        {
            "model": {"sha256": "aaa"},
            "strategy": {"strategy": "ort_all", "config": {"precision": "int8_static"}},
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": 10.0, "p95": 11.0}},
            "fidelity": {"cosine_similarity": 0.80},
            "constraints": {"enforced": True, "ok": False, "violations": ["min_cosine_similarity_not_met"]},
            "constraint_ok": False,
        },
        {
            "model": {"sha256": "aaa"},
            "strategy": {"strategy": "ort_basic", "config": {"precision": "fp32"}},
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": 15.0, "p95": 16.0}},
            "fidelity": {"cosine_similarity": 0.9999},
            "constraints": {"enforced": True, "ok": True, "violations": []},
            "constraint_ok": True,
        },
        {
            "model": {"sha256": "bbb"},
            "strategy": {"strategy": "baseline", "config": {"precision": "fp32"}},
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": 1.0, "p95": 1.0}},
            "fidelity": {"cosine_similarity": 1.0},
        },
    ]
    text = format_history_feedback(records, model_sha256="aaa")
    assert "[VIOLATION: min_cosine_similarity_not_met]" in text
    assert "[BEST]" in text
    assert "ort_all" in text and "ort_basic" in text
    assert "bbb" not in text
    # Violating faster record must NOT get [BEST]
    for line in text.splitlines():
        if "ort_all" in line:
            assert "[BEST]" not in line
        if "ort_basic" in line:
            assert "[BEST]" in line


def test_extract_yolo_box_metrics_and_missing_fields() -> None:
    from types import SimpleNamespace
    from compiler.evaluation.accuracy import extract_yolo_box_metrics

    full = extract_yolo_box_metrics(SimpleNamespace(box=SimpleNamespace(map50=0.61, map=0.45, mp=0.72, mr=0.58)))
    assert full["map50"] == pytest.approx(0.61)
    assert full["map50_95"] == pytest.approx(0.45)
    assert full["precision"] == pytest.approx(0.72)
    assert full["recall"] == pytest.approx(0.58)
    assert "missing_metrics" not in full

    partial = extract_yolo_box_metrics(SimpleNamespace(box=SimpleNamespace(map50=0.5, map=0.3)))
    assert partial["precision"] is None and partial["recall"] is None
    assert set(partial["missing_metrics"]) == {"precision", "recall"}


def test_pipeline_timing_and_multi_sample_fidelity(tiny_path) -> None:
    from compiler.pipeline import compile_and_benchmark

    rec = compile_and_benchmark(
        tiny_path,
        strategy_name="ort_extended",
        check_fidelity=True,
        fidelity_samples=5,
        warmup=1,
        iters=3,
        enforce_constraints=True,
        max_latency_ms=80.0,
    )
    assert rec["fidelity"]["samples"] == 5
    assert rec["fidelity"]["input_source"] == "synthetic"
    assert rec["timing"]["recommend_ms"] >= 0.0
    assert rec["timing"]["compile_ms"] >= 0.0
    assert rec["compile"]["model_size_mb"] > 0.0
    assert rec["compile"]["compiled_size_mb"] > 0.0
    assert rec["compile"]["precision_effective"] == "fp32"
    assert rec["compile"]["quantized_op_count"] == 0
    assert rec["constraint_ok"] is True


def test_schema_requires_config_validates_threads_and_available_ep() -> None:
    from compiler.strategies import available_execution_providers, canonicalize_config, search_space

    with pytest.raises(SchemaError):
        validate_llm_proposal({"strategy": "ort_all", "rationale": "missing config", "source": "unit"})

    # Legacy opt-out works only when require_config=False
    validate_llm_proposal({"strategy": "ort_all", "rationale": "ok", "source": "unit"}, require_config=False)

    base_cfg = {
        "execution_provider": "CPUExecutionProvider",
        "graph_optimization_level": "all",
        "precision": "fp32",
        "execution_mode": "sequential",
        "intra_op_num_threads": 0,
        "inter_op_num_threads": 1,
        "enable_mem_pattern": True,
    }
    with pytest.raises(SchemaError):
        validate_llm_proposal({"strategy": "ort_all", "config": base_cfg, "rationale": "0 threads", "source": "unit"})

    bad_ep = dict(base_cfg, intra_op_num_threads=4, execution_provider="XNNPACKExecutionProvider")
    with pytest.raises(SchemaError):
        validate_llm_proposal({"strategy": "ort_all", "config": bad_ep, "rationale": "unavailable ep", "source": "unit"})

    bad_fp16 = dict(base_cfg, intra_op_num_threads=4, precision="fp16")
    with pytest.raises(SchemaError):
        validate_llm_proposal({"strategy": "ort_all", "config": bad_fp16, "rationale": "fp16 blocked", "source": "unit"})

    space = search_space()
    assert tuple(space["execution_provider"]) == tuple(available_execution_providers())

    canon, resolved, notes = canonicalize_config(
        dict(base_cfg, intra_op_num_threads=4, inter_op_num_threads=2),
        strategy_name="ort_all",
    )
    assert canon["inter_op_num_threads"] == 1
    assert resolved == "ort_all"
    assert any("inter_op" in n for n in notes)


def test_recommend_strategy_rejects_duplicates_and_reports_canonicalized(tiny_path) -> None:
    from compiler.llm.llm_client import proposal_from_dict

    summary = summarize_graph(load_graph(tiny_path))
    dup_cfg = {
        "execution_provider": "CPUExecutionProvider",
        "graph_optimization_level": "extended",
        "precision": "fp32",
        "execution_mode": "sequential",
        "intra_op_num_threads": 2,
        "inter_op_num_threads": 2,  # dead knob -> canonicalized to 1
        "enable_mem_pattern": True,
    }
    history = [
        {
            "model": {"sha256": summary.sha256},
            "strategy": {"strategy": "ort_extended", "config": dict(dup_cfg, inter_op_num_threads=1)},
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": 1.0, "p95": 1.2}},
        }
    ]
    always_dup = MockLlmClient(
        {
            "strategy": "ort_extended",
            "config": dup_cfg,
            "rationale": "repeat exact equivalent config",
            "source": "mock",
        }
    )
    with pytest.raises(SchemaError, match="Duplicate configuration"):
        recommend_strategy(summary, client=always_dup, history_feedback=history, fallback_on_error=False)

    fallback_rec = recommend_strategy(summary, client=always_dup, history_feedback=history, fallback_on_error=True)
    assert fallback_rec.fallback_triggered is True
    assert "Duplicate configuration" in (fallback_rec.rejection_reason or "")

    class _RetryOnceClient:
        name = "retry_once"

        def __init__(self) -> None:
            self.calls = 0

        def propose(self, _summary, *, history_feedback=None):
            self.calls += 1
            if self.calls == 1:
                return proposal_from_dict(
                    {"strategy": "ort_extended", "config": dup_cfg, "rationale": "first duplicate", "source": "mock"}
                )
            assert history_feedback and any(
                "duplicate_config_rejected" in ((r.get("constraints") or {}).get("violations") or [])
                for r in history_feedback
            )
            return proposal_from_dict(
                {
                    "strategy": "ort_all",
                    "config": dict(dup_cfg, graph_optimization_level="all", inter_op_num_threads=1, intra_op_num_threads=4),
                    "rationale": "distinct config on retry",
                    "source": "mock",
                }
            )

    retried = recommend_strategy(summary, client=_RetryOnceClient(), history_feedback=history, max_dedup_retries=1)
    assert retried.fallback_triggered is False
    assert retried.strategy.ort_graph_opt == "all"
    assert retried.proposal.first_try_valid is False
    assert retried.proposal.attempts == 2


def test_ablation_prompts_and_strict_budget_truncation(tiny_path) -> None:
    from compiler.llm.prompts import (
        SYSTEM_PROMPT_NO_HW_RULES,
        SYSTEM_PROMPT_NO_RULES,
        allowlist_block,
        build_prompt_report,
    )
    from compiler.strategies import search_space

    assert "ARM64" not in SYSTEM_PROMPT_NO_HW_RULES
    assert "4-8 shared" not in SYSTEM_PROMPT_NO_HW_RULES
    assert "Decision rules" not in SYSTEM_PROMPT_NO_RULES
    assert str(search_space()["execution_provider"]) in allowlist_block()

    summary = summarize_graph(load_graph(tiny_path))
    hist = [
        {
            "model": {"sha256": summary.sha256},
            "strategy": {"strategy": "ort_all", "config": {"precision": "fp32", "intra_op_num_threads": t}},
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": 1.0, "p95": 1.2}},
        }
        for t in (1, 2, 4, 8)
    ]
    with pytest.raises(ValueError, match="exceeds max_chars"):
        build_prompt_report(summary, history_feedback=hist, max_chars=500, strict=True)


def test_quantizer_op_count_and_static_calibration_gate(tiny_path) -> None:
    from compiler.optimization.quantizer import count_quantized_ops

    raw = tiny_path.read_bytes()
    assert count_quantized_ops(raw) == 0

    q_dyn = quantize_model_bytes(raw, "int8_dynamic")
    assert count_quantized_ops(q_dyn) > 0

    with pytest.raises(ValueError, match="calibration_images"):
        quantize_model_bytes(raw, "int8_static")

    static_strat = strategy_from_config(
        "ort_extended",
        {
            "execution_provider": "CPUExecutionProvider",
            "graph_optimization_level": "extended",
            "precision": "int8_static",
            "execution_mode": "sequential",
            "intra_op_num_threads": 2,
            "inter_op_num_threads": 1,
            "enable_mem_pattern": True,
        },
    )
    rec = compile_and_benchmark(tiny_path, strategy_obj=static_strat, enforce_constraints=True, warmup=1, iters=1)
    assert rec["compile"]["ok"] is False
    assert rec["constraint_ok"] is False


def test_pipeline_input_dtypes_dynamic_non_batch_and_isolated_rss(tiny_path, tmp_path) -> None:
    from compiler.pipeline import compile_and_benchmark_isolated

    x_dyn = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "C"])
    y_dyn = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, "C"])
    dyn_model = helper.make_model(
        helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "dyn_c", [x_dyn], [y_dyn]),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    dyn_path = tmp_path / "dyn_c.onnx"
    onnx.save(dyn_model, dyn_path)

    fail_rec = compile_and_benchmark(dyn_path, strategy_name="ort_basic", warmup=1, iters=1)
    assert fail_rec["compile"]["ok"] is False
    assert "dynamic non-batch" in (fail_rec["compile"]["error"] or "")

    ok_rec = compile_and_benchmark(
        dyn_path,
        strategy_name="ort_basic",
        input_shapes={"x": [1, 4]},
        warmup=1,
        iters=1,
    )
    assert ok_rec["compile"]["ok"] is True

    x_i64 = helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 4])
    y_f32 = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])
    cast_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Cast", ["ids"], ["out"], to=TensorProto.FLOAT)],
            "i64_in",
            [x_i64],
            [y_f32],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    cast_path = tmp_path / "i64.onnx"
    onnx.save(cast_model, cast_path)
    cast_rec = compile_and_benchmark(cast_path, strategy_name="ort_basic", warmup=1, iters=1)
    assert cast_rec["compile"]["ok"] is True

    iso_rec = compile_and_benchmark_isolated(tiny_path, strategy_name="ort_extended", check_fidelity=False, warmup=1, iters=2)
    assert iso_rec["compile"]["ok"] is True
    assert iso_rec["benchmark"]["peak_rss_mb"] > 0.0


def test_prompt_rules_client_and_signed_regret(tiny_path) -> None:
    from compiler.llm.llm_client import PromptRulesClient

    summary = summarize_graph(load_graph(tiny_path))
    client = PromptRulesClient()
    seen: list[dict[str, object]] = []
    configs: list[str] = []
    for _ in range(3):
        rec = recommend_strategy(summary, client=client, history_feedback=seen or None)
        configs.append(str(rec.strategy.config_dict()))
        seen.append({"model": {"sha256": summary.sha256}, "strategy": rec.to_dict()})
    assert len(set(configs)) == 3
    assert compute_regret(4.0, 5.0) == pytest.approx(-0.2)


def test_gate_rejects_unavailable_provider(monkeypatch) -> None:
    import onnxruntime as ort
    from compiler.strategies import validate_strategy_config
    from nnc.backends.ort_cpu import OrtCpuBackend

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    bad_cfg = {
        "execution_provider": "XNNPACKExecutionProvider",
        "graph_optimization_level": "extended",
        "precision": "fp32",
        "execution_mode": "sequential",
        "intra_op_num_threads": 2,
        "inter_op_num_threads": 1,
        "enable_mem_pattern": True,
    }
    with pytest.raises(ValueError, match="not available"):
        validate_strategy_config(bad_cfg, check_available=True)

    with pytest.raises(SchemaError, match="not available"):
        validate_llm_proposal(
            {"strategy": "ort_extended", "config": bad_cfg, "rationale": "xnnpack test", "source": "unit"}
        )

    backend = OrtCpuBackend()
    with pytest.raises(RuntimeError, match="not available"):
        backend.compile(b"", graph_opt="extended", execution_provider="XNNPACKExecutionProvider")


def test_schema_matches_search_space() -> None:
    from compiler.schema_validate import LLM_PROPOSAL_SCHEMA_PATH, load_schema
    from compiler.strategies import canonicalize_config, enumerate_strategy_space, proposal_json_schema

    checked_in = load_schema(LLM_PROPOSAL_SCHEMA_PATH)
    generated = proposal_json_schema()
    assert checked_in == generated

    space = enumerate_strategy_space(include_int8_static=False, only_available_eps=True)
    unique_canon = {
        str(canonicalize_config(s.config_dict(), strategy_name=s.name)[0])
        for s in space
    }
    assert len(space) == 256
    assert len(unique_canon) < len(space)


def test_rq2_reference_is_labelled_and_failed_compile_not_substituted(tiny_path, tmp_path) -> None:
    import json
    from compiler.llm.llm_client import resolve_provider_config
    from scripts.run_rq_benchmarks import calibrate_all_rq2_files

    url, mod, key = resolve_provider_config("custom_vllm", model="qwen3", base_url="http://localhost:8000/v1", api_key="k")
    assert (url, mod, key) == ("http://localhost:8000/v1", "qwen3", "k")

    bad_cfg = {
        "execution_provider": "CPUExecutionProvider",
        "graph_optimization_level": "extended",
        "precision": "int8_static",
        "execution_mode": "sequential",
        "intra_op_num_threads": 2,
        "inter_op_num_threads": 1,
        "enable_mem_pattern": True,
    }
    good_strat = strategy_from_config(
        "ort_all",
        {
            "execution_provider": "CPUExecutionProvider",
            "graph_optimization_level": "all",
            "precision": "fp32",
            "execution_mode": "sequential",
            "intra_op_num_threads": 2,
            "inter_op_num_threads": 1,
            "enable_mem_pattern": True,
        },
    )
    rq2_file = tmp_path / "rq2_tiny_fixture.json"
    rq2_file.write_text(
        json.dumps(
            {
                "model": str(tiny_path),
                "methods": {
                    "oracle": {"latency_ms": 1.0, "evals": 256, "config": good_strat.config_dict()},
                    "broken_pick": {"latency_ms": 0.5, "evals": 1, "config": bad_cfg},
                },
            }
        ),
        encoding="utf-8",
    )
    calibrate_all_rq2_files(
        warmup=1,
        iters=2,
        results_dir=tmp_path,
        models=(("tiny_fixture", str(tiny_path)),),
        check_fidelity=True,
    )
    updated = json.loads(rq2_file.read_text(encoding="utf-8"))
    assert updated["methods"]["oracle"]["config"] == good_strat.config_dict()
    assert updated["methods"]["broken_pick"]["latency_ms"] is None
    assert updated["methods"]["broken_pick"]["compile_ok"] is False
    assert "calibration_error" in updated["methods"]["broken_pick"]
    assert updated["reference"]["kind"] == "best_known_after_matched_remeasure"
    assert updated["reference"]["source_method"] == "oracle"
    assert updated["reference"]["sweep_winner_config"] == good_strat.config_dict()
    assert "regret_vs_best_known" in updated["methods"]["oracle"]


def test_solid_registries_and_yaml_config_extensibility(tiny_path, tmp_path) -> None:
    from compiler.config import ProviderPreset, load_compiler_settings
    from compiler.llm.llm_client import AdvisorRegistry
    from compiler.llm.transport import ProviderRegistry
    from compiler.optimization.quantizer import QuantizationContext, QuantizationStrategy, QuantizerRegistry
    from compiler.pipeline import CompilerPipeline
    from nnc.backends.base import Backend, BackendRegistry, CompiledModel

    # 1. Config loads custom YAML overrides cleanly
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text("constraints:\n  min_cosine: 0.97\n  max_latency_ms: 42.0\n", encoding="utf-8")
    settings = load_compiler_settings(custom_yaml)
    assert settings.constraints.min_cosine == pytest.approx(0.97)
    assert settings.constraints.max_latency_ms == pytest.approx(42.0)

    # 2. ProviderRegistry + AdvisorRegistry extend without code modification (OCP)
    preg = ProviderRegistry()
    preg.register(ProviderPreset(name="custom_ep", base_url="http://127.0.0.1:9999/v1", model="m1", env_keys=(), default_key="tok"))
    areg = AdvisorRegistry(provider_registry=preg)
    advisor = areg.build("custom_ep")
    assert advisor.model == "m1"
    assert advisor.base_url == "http://127.0.0.1:9999/v1"

    # 3. BackendRegistry + QuantizerRegistry plug into CompilerPipeline without modifying pipeline.py (DIP/LSP)
    class _DummyBackend(Backend):
        name = "dummy"
        supports_fidelity_reference = False

        def available(self):
            return True, None

        def compile(self, model_bytes: bytes, *, graph_opt: str) -> CompiledModel:
            class _FakeIn:
                name = "x"
                shape = [1, 1, 8, 8]
                type = "tensor(float)"

            class _FakeSess:
                def get_inputs(self):
                    return [_FakeIn()]

            return CompiledModel(backend="dummy", session=_FakeSess(), input_names=("x",), output_names=("y",), providers=("DummyEP",))

        def infer(self, compiled, feeds):
            return [feeds["x"] * 0.0]

    class _IdentityQuantizer(QuantizationStrategy):
        precision = "fp32"

        def __init__(self) -> None:
            self.called = False

        def quantize(self, model_bytes: bytes, context: QuantizationContext) -> bytes:
            _ = context
            self.called = True
            return model_bytes

    breg = BackendRegistry()
    breg.register("dummy", _DummyBackend)
    qreg = QuantizerRegistry()
    q_impl = _IdentityQuantizer()
    qreg.register(q_impl)

    pipeline = CompilerPipeline(backend_registry=breg, quantizer_registry=qreg)
    rec = pipeline.run(tiny_path, backend_name="dummy", strategy_name="ort_basic", warmup=1, iters=2)
    assert rec["compile"]["ok"] is True
    assert q_impl.called is True
    assert rec["compile"]["providers"] == ["DummyEP"]
