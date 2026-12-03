"""Unit tests covering adapted runtime, telemetry, deployment, fidelity, and search-harness fixes."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.error

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from compiler.cli import main as cli_main
from compiler.deploy import export_deployment, load_deployment, strategy_from_result
from compiler.evaluation.baselines import run_oracle_and_baselines
from compiler.evaluation.fidelity import compare_outputs, compare_outputs_multi
from compiler.evaluation.loop import measure_config, run_llm_loop
from compiler.evaluation.memory import measure_peak_rss_isolated
from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.llm.llm_client import MockLlmClient, PromptRulesClient, proposal_from_dict
from compiler.llm.prompts import (
    PromptBudgetError,
    build_prompt_report,
    build_system_prompt,
    format_history_feedback,
)
from compiler.llm.recommendation_engine import DuplicateProposalError, recommend_strategy
from compiler.llm.transport import OpenAICompatibleTransport, TransportError
from compiler.optimization.quantizer import QuantizationError, count_quantized_ops, quantize_model
from compiler.pipeline import InputSpecError, compile_and_benchmark, evaluate_constraints, input_feeds
from compiler.schema_validate import SchemaError, check_schema_consistency, validate_llm_proposal
from compiler.strategies import (
    canonicalize_config,
    enumerate_strategy_space,
    from_ort_provider,
    proposal_json_schema,
    strategy_from_config,
    strategy_from_saved,
    to_ort_provider,
    validate_strategy_config,
)
from compiler.telemetry import TelemetrySampler, parse_tegrastats_line, summarize_samples


def _cfg(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "execution_provider": "CPUExecutionProvider",
        "graph_optimization_level": "extended",
        "precision": "fp32",
        "execution_mode": "sequential",
        "intra_op_num_threads": 4,
        "inter_op_num_threads": 1,
        "enable_mem_pattern": True,
    }
    base.update(overrides)
    return base


def _payload(**overrides: object) -> dict[str, object]:
    return {
        "strategy": "ort_extended",
        "config": _cfg(**overrides),
        "rationale": "unit test proposal",
        "source": "unit_test",
    }


def _conv_bias_model_bytes() -> bytes:
    rng = np.random.default_rng(0)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])
    w = numpy_helper.from_array(rng.standard_normal((4, 3, 3, 3)).astype(np.float32), "w")
    b = numpy_helper.from_array(rng.standard_normal((4,)).astype(np.float32), "b")
    node = helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[1, 1, 1, 1], name="conv0")
    graph = helper.make_graph([node], "conv_bias", [x], [y], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    return model.SerializeToString()


def test_schema_consistency_and_ort_defaults() -> None:
    check_schema_consistency()
    assert "config" in proposal_json_schema()["required"]
    with pytest.raises(ValueError):
        validate_strategy_config(_cfg(intra_op_num_threads=0))
    validate_strategy_config(_cfg(intra_op_num_threads=0), allow_ort_defaults=True)
    saved = strategy_from_saved({"config": _cfg(intra_op_num_threads=0, inter_op_num_threads=0)})
    assert saved.intra_op_num_threads == 0


def test_provider_name_normalization_and_fallback_guard(tiny_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    from nnc.backends.ort_cpu import OrtCpuBackend, ProviderFallbackError

    assert to_ort_provider("XNNPACKExecutionProvider") == "XnnpackExecutionProvider"
    assert to_ort_provider("TensorRTExecutionProvider") == "TensorrtExecutionProvider"
    assert from_ort_provider("XnnpackExecutionProvider") == "XNNPACKExecutionProvider"
    assert from_ort_provider("TensorrtExecutionProvider") == "TensorRTExecutionProvider"

    class _FakeSession:
        def __init__(self, *args: object, **kwargs: object) -> None:
            _ = args, kwargs

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def get_inputs(self) -> list[object]:
            return []

        def get_outputs(self) -> list[object]:
            return []

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)
    with pytest.raises(ProviderFallbackError, match="CPUExecutionProvider"):
        OrtCpuBackend().compile(
            tiny_path.read_bytes(),
            graph_opt="extended",
            execution_provider="TensorRTExecutionProvider",
        )


def test_canonical_space_and_gpu_thread_normalization() -> None:
    raw = enumerate_strategy_space(providers=["CPUExecutionProvider"], canonical=False)
    canon = enumerate_strategy_space(providers=["CPUExecutionProvider"], canonical=True)
    assert len(raw) == 256
    assert len(canon) == 128
    assert len({s.config_key() for s in canon}) == 128

    gpu_cfg, _, notes = canonicalize_config(
        _cfg(execution_provider="CUDAExecutionProvider", intra_op_num_threads=8, inter_op_num_threads=2),
        strategy_name="ort_extended",
    )
    assert gpu_cfg["intra_op_num_threads"] == 1
    assert gpu_cfg["inter_op_num_threads"] == 1
    assert notes


def test_quantizer_diagnostics_and_trt_fp16_passthrough(tiny_path: Path) -> None:
    biased = _conv_bias_model_bytes()
    out_dyn, info_dyn = quantize_model(biased, "int8_dynamic")
    assert info_dyn["quantized_op_count"] == 0
    assert str(info_dyn["precision_effective"]).startswith("fp32")
    assert count_quantized_ops(out_dyn) == 0

    raw_tiny = tiny_path.read_bytes()
    fp16_trt, info_trt = quantize_model(raw_tiny, "fp16", execution_provider="TensorRTExecutionProvider")
    assert fp16_trt == raw_tiny
    assert "TensorRT" in str(info_trt["precision_effective"])

    with pytest.raises(QuantizationError):
        quantize_model(biased, "int8_static")
    _, info_rand = quantize_model(biased, "int8_static", allow_random_calibration=True)
    assert info_rand["calibration"] == {"kind": "random_tensors", "count": 8}


def test_per_output_cosine_and_relative_l2_gate() -> None:
    big = np.ones((1, 1024), dtype=np.float32) * 100.0
    small_ref = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    small_bad = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    single = compare_outputs([big, small_ref], [big, small_bad])
    assert single["cosine_similarity"] > 0.99
    assert single["min_output_cosine_similarity"] < 0.5
    assert single["relative_l2_error"] > 0.0

    multi = compare_outputs_multi([[big, small_ref]], [[big, small_bad]])
    assert multi["min_output_cosine_similarity"] < 0.5
    gate = evaluate_constraints(
        compile_ok=True,
        p95_latency_ms=1.0,
        fidelity=multi,
        enforce_constraints=True,
    )
    assert gate["ok"] is False
    assert "min_cosine_similarity_not_met" in gate["violations"]


def test_input_spec_error_and_host_probes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from nnc.backends.ort_cpu import OrtCpuBackend
    from nnc.backends.tensorrt import jetson_probe, nvidia_probe
    from nnc.probe import probe_host_light

    ids = helper.make_tensor_value_info("ids", TensorProto.INT64, ["batch", "seq"])
    out = helper.make_tensor_value_info("out", TensorProto.INT64, ["batch", "seq"])
    graph = helper.make_graph([helper.make_node("Identity", ["ids"], ["out"])], "dyn", [ids], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    compiled = OrtCpuBackend().compile(model.SerializeToString(), graph_opt="disable")
    with pytest.raises(InputSpecError):
        input_feeds(compiled, model, np.random.default_rng(0))
    feeds = input_feeds(compiled, model, np.random.default_rng(0), input_shapes={"ids": [1, 5]})
    assert feeds["ids"].shape == (1, 5) and feeds["ids"].dtype == np.int64

    probe_host_light.cache_clear()
    light = probe_host_light()
    assert "platform" in light and "jetson" in light and "onnxruntime" in light
    assert isinstance(nvidia_probe(), tuple) and isinstance(jetson_probe(), tuple)

    fake_release = tmp_path / "nv_tegra_release"
    fake_release.write_text("# R36 (release)\n", encoding="utf-8")
    monkeypatch.setattr(
        "nnc.backends.tensorrt.Path",
        lambda p: fake_release if str(p) == "/etc/nv_tegra_release" else Path("/nonexistent_xyz_nnc"),
    )
    j_ok, j_ev = jetson_probe()
    assert j_ok is True and "jetson" in j_ev


def test_telemetry_parsing_throttling_and_prompt_feedback() -> None:
    line = (
        "RAM 2448/7620MB (lfb 1x4MB) CPU [12%@1510,8%@1510,5%@1510,9%@1510] GR3D_FREQ 37%@[624] "
        "cpu@52.5C soc2@49.1C gpu@50.2C VDD_IN 6120mW/6000mW VDD_CPU_GPU_CV 1800mW/1700mW"
    )
    parsed = parse_tegrastats_line(line)
    assert parsed["ram_used_mb"] == 2448.0
    assert parsed["gpu_util_pct"] == 37.0
    assert abs(parsed["power_w"] - 6.12) < 1e-9

    summ = summarize_samples([dict(parsed, cpu_freq_mhz=[1510.0])] * 3 + [dict(parsed, cpu_freq_mhz=[900.0])], source="tegrastats")
    assert summ["throttled"] is True
    assert any("cpu_freq_drop" in r for r in summ["throttle_reasons"])

    with TelemetrySampler(interval_s=0.05, source="sysfs") as sampler:
        pass
    assert sampler.summary()["source"] == "sysfs"

    hist_text = format_history_feedback(
        [
            {
                "model": {"sha256": "abc"},
                "strategy": {"strategy": "ort_extended", "config": _cfg()},
                "compile": {"ok": True},
                "benchmark": {"latency_ms": {"mean": 1.0, "p95": 1.2}},
                "fidelity": {"cosine_similarity": 0.9999, "min_output_cosine_similarity": 0.9995},
                "telemetry": {"summary": summ},
            }
        ],
        model_sha256="abc",
    )
    assert "hw[" in hist_text and "power_w=6.1" in hist_text and "THROTTLED" in hist_text


def test_prompt_variants_and_strict_budget(tiny_path: Path) -> None:
    summary = summarize_graph(load_graph(tiny_path))
    hist = [
        {
            "model": {"sha256": summary.sha256},
            "strategy": {"strategy": "ort_all", "config": _cfg()},
            "compile": {"ok": True},
            "benchmark": {"latency_ms": {"mean": 1.0, "p95": 1.5}},
        }
    ]
    full = build_prompt_report(summary, history_feedback=hist, hardware="HW-X")["prompt"]
    assert "Graph context JSON" in full and "HW-X" in full and "p95_ms=1.5" in full
    assert "Graph summary JSON" in build_prompt_report(summary, variant="basic_graph")["prompt"]
    assert "not provided" in build_prompt_report(summary, variant="no_graph")["prompt"]
    assert "Generic CPU" in build_prompt_report(summary, variant="generic_hw", hardware="HW-X")["prompt"]
    assert "p95_ms=1.5" not in build_prompt_report(summary, history_feedback=hist, variant="no_history")["prompt"]
    assert "Decision rules" in build_system_prompt("full")
    assert "Decision rules" not in build_system_prompt("no_rules")
    assert "intra_op_num_threads=4" not in build_system_prompt("no_hw_priors")
    with pytest.raises(PromptBudgetError):
        build_prompt_report(summary, max_chars=250, strict_budget=True)


def test_rejection_classification_and_dedup_without_history(tiny_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    summary = summarize_graph(load_graph(tiny_path))
    seen = [_cfg()]
    client = MockLlmClient(sequence=[_payload(), _payload(intra_op_num_threads=2)])
    rec = recommend_strategy(summary, client=client, exclude_configs=seen)
    assert rec.strategy.intra_op_num_threads == 2
    assert rec.duplicate_retries == 1 and rec.llm_calls == 2

    with pytest.raises(DuplicateProposalError):
        recommend_strategy(summary, client=MockLlmClient(_payload()), exclude_configs=seen)

    res = run_llm_loop(
        tiny_path,
        MockLlmClient(_payload()),
        rounds=3,
        use_history=False,
        measure_kwargs={"warmup": 1, "iters": 2, "telemetry": "off", "fidelity_samples": 1},
    )
    assert res["unique_configs_measured"] <= 2
    assert res["gate_rejections"].get("duplicate", 0) >= 1

    def _boom(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", _boom)
    transport = OpenAICompatibleTransport(base_url="http://127.0.0.1:9/v1", api_key="k", model="m", max_transport_retries=0)
    with pytest.raises(TransportError):
        transport.chat(system_msg="s", user_msg="u")


def test_deployment_export_load_and_cli_subcommands(tiny_path: Path, tmp_path: Path) -> None:
    strat = strategy_from_config("ort_extended", _cfg(precision="int8_dynamic", intra_op_num_threads=2))
    out_dir = tmp_path / "deploy"
    json_path = export_deployment(tiny_path, strat, out_dir)
    data, session, manifest = load_deployment(json_path)
    assert session["intra_op_num_threads"] == 2
    assert session["precision"] == "int8_dynamic"
    assert manifest["quantization"]["quantized_op_count"] > 0
    assert manifest["verified_providers"][0] == "CPUExecutionProvider"
    assert strategy_from_result(manifest).intra_op_num_threads == 2

    # Hash verification failure on tampered ONNX artifact
    onnx_file = out_dir / manifest["artifact"]["path"]
    onnx_file.write_bytes(data + b"tamper")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_deployment(json_path)

    # CLI subcommands: schema + export-deployment + device-check
    assert cli_main(["schema"]) == 0
    cfg_file = tmp_path / "best.json"
    cfg_file.write_text(json.dumps({"config": _cfg(intra_op_num_threads=2), "passes": ["onnx_shape_infer"]}), encoding="utf-8")
    assert cli_main(["export-deployment", "--model", str(tiny_path), "--config", str(cfg_file), "--out", str(tmp_path / "cli_out")]) == 0
    assert (tmp_path / "cli_out" / "tiny_cnn.deploy.json").is_file()
    assert cli_main(["device-check", "--model", str(tiny_path)]) == 0


def test_isolated_memory_and_rq2_categorical_tpe_harness(tiny_path: Path, tmp_path: Path) -> None:
    rec = compile_and_benchmark(
        tiny_path,
        strategy_name="ort_extended",
        warmup=1,
        iters=3,
        fidelity_samples=2,
        measure_memory=True,
        telemetry="sysfs",
    )
    assert rec["compile"]["ok"] is True
    assert rec["benchmark"]["memory_isolated"]["ok"] is True
    assert rec["benchmark"]["peak_rss_mb"] > 0.0
    assert rec["telemetry"]["summary"]["source"] == "sysfs"

    client = MockLlmClient(sequence=[_payload(), _payload(intra_op_num_threads=2), _payload(intra_op_num_threads=1)])
    out_json = tmp_path / "rq2.json"
    rep = run_oracle_and_baselines(
        tiny_path,
        warmup=1,
        iters=3,
        budget_evals=4,
        seeds=[0, 1],
        llm_client=client,
        llm_rounds=3,
        remeasure_repeats=1,
        providers=["CPUExecutionProvider"],
        measure_kwargs={"telemetry": "off", "fidelity_samples": 2},
        out_json=out_json,
    )
    assert rep["space_size"] == 128 and rep["space_size_raw"] == 256
    assert rep["reference"]["sweep_winner_config"] == rep["sweep"]["winner_config"]
    assert rep["reference"]["best_known_ms"] is not None
    assert len(rep["methods"]["random_search"]["per_seed"]) == 2
    assert len(rep["methods"]["bayesian_opt"]["per_seed"]) == 2
    assert rep["methods"]["llm_multi_turn"]["unique_configs_measured"] == 3
    for method in rep["methods"].values():
        assert "regret_vs_sweep_winner" in method
        assert "regret_vs_best_known" in method

    # Also verify direct measure_peak_rss_isolated API
    mem_res = measure_peak_rss_isolated(
        tiny_path.read_bytes(),
        {"graph_opt": "basic"},
        {"input": np.zeros((1, 1, 8, 8), dtype=np.float32)},
        runs=2,
    )
    assert mem_res["ok"] is True and mem_res["peak_rss_mb"] > 0.0
