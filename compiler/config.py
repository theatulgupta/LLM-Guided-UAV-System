"""Centralized, YAML-backed configuration dataclasses for the Neural Network Compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "compiler.yaml"


@dataclass(frozen=True, slots=True)
class ConstraintSettings:
    """Default correctness and latency acceptance gate settings."""

    enforce_constraints: bool = False
    min_cosine: float = 0.99
    max_latency_ms: float | None = 80.0


@dataclass(frozen=True, slots=True)
class BenchmarkSettings:
    """Default compilation, fidelity, and latency measurement settings."""

    warmup_iterations: int = 10
    measured_iterations: int = 50
    fidelity_samples: int = 20
    seed: int = 0
    isolated_rss_warmup: int = 1
    isolated_rss_iters: int = 2


@dataclass(frozen=True, slots=True)
class PromptSettings:
    """Character budget and heuristic tier thresholds for prompting and rules."""

    objective: str = "Minimize P95 inference latency under 80 ms while preserving accuracy (cosine_similarity >= 0.99)"
    max_chars: int = 3200
    max_history_entries: int = 4
    max_notes: int = 4
    tiny_graph_max_nodes: int = 8
    tiny_model_gflops: float = 0.05
    heavy_model_gflops: float = 2.0


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """Metadata describing an OpenAI-compatible LLM provider preset."""

    name: str
    base_url: str
    model: str
    env_keys: tuple[str, ...]
    default_key: str = ""


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    """Provider registry, retry backoff, and client factory defaults."""

    default_backend: str = "heuristic"
    request_timeout_s: float = 120.0
    max_transport_retries: int = 3
    retry_base_delay_s: float = 6.0
    retry_max_delay_s: float = 20.0
    presets: dict[str, ProviderPreset] = field(default_factory=dict)
    fallback_api_key_envs: tuple[str, ...] = (
        "NNC_LLM_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
    )
    outlines_default_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@dataclass(frozen=True, slots=True)
class QuantizationSettings:
    """Parameters governing quantization preprocessing and quantized-op verification."""

    default_static_target_hw: tuple[int, int] = (640, 640)
    dynamic_preprocess_attempts: tuple[bool, ...] = (False, True)
    quantized_op_types: frozenset[str] = frozenset(
        {
            "QuantizeLinear",
            "DequantizeLinear",
            "DynamicQuantizeLinear",
            "DynamicQuantizeMatMul",
            "MatMulInteger",
            "MatMulIntegerToFloat",
            "ConvInteger",
            "QLinearConv",
            "QLinearMatMul",
            "QGemm",
        }
    )


@dataclass(frozen=True, slots=True)
class TelemetrySettings:
    """Defaults for hardware telemetry polling and thermal/frequency throttling thresholds."""

    source: str = "auto"
    interval_s: float = 0.25
    throttle_temp_c: float = 85.0
    throttle_freq_drop: float = 0.15


@dataclass(frozen=True, slots=True)
class DeploySettings:
    """Defaults for deployment artifact bundling and provider cache directories."""

    schema_version: int = 1
    trt_cache_dir: str = "experiments/cache/trt"


@dataclass(frozen=True, slots=True)
class CompilerSettings:
    """Root settings object composed of typed domain setting sections."""

    results_dir: str = "experiments/results"
    preferred_execution_provider: str = "CPUExecutionProvider"
    constraints: ConstraintSettings = field(default_factory=ConstraintSettings)
    benchmark: BenchmarkSettings = field(default_factory=BenchmarkSettings)
    prompts: PromptSettings = field(default_factory=PromptSettings)
    providers: ProviderSettings = field(default_factory=ProviderSettings)
    quantization: QuantizationSettings = field(default_factory=QuantizationSettings)
    telemetry: TelemetrySettings = field(default_factory=TelemetrySettings)
    deploy: DeploySettings = field(default_factory=DeploySettings)


def _parse_presets(raw_presets: dict[str, Any]) -> dict[str, ProviderPreset]:
    parsed: dict[str, ProviderPreset] = {}
    for name, item in raw_presets.items():
        if not isinstance(item, dict):
            continue
        parsed[str(name).strip().lower()] = ProviderPreset(
            name=str(name).strip().lower(),
            base_url=str(item.get("base_url", "")),
            model=str(item.get("model", "")),
            env_keys=tuple(str(k) for k in (item.get("env_keys") or ())),
            default_key=str(item.get("default_key", "")),
        )
    return parsed


def load_compiler_settings(config_path: Path | str | None = None) -> CompilerSettings:
    """Load CompilerSettings from YAML (defaulting to NNC_CONFIG or configs/compiler.yaml)."""
    raw_path = config_path or os.environ.get("NNC_CONFIG") or DEFAULT_CONFIG_PATH
    path = Path(raw_path)
    if not path.is_file():
        return CompilerSettings()

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    defaults = raw.get("defaults") or {}
    c_raw = raw.get("constraints") or {}
    b_raw = raw.get("benchmark") or {}
    p_raw = raw.get("prompts") or {}
    pr_raw = raw.get("providers") or {}
    q_raw = raw.get("quantization") or {}
    t_raw = raw.get("telemetry") or {}
    d_raw = raw.get("deploy") or {}

    hw = tuple(int(x) for x in (q_raw.get("default_static_target_hw") or (640, 640)))
    base_defaults = CompilerSettings()
    return CompilerSettings(
        results_dir=str(defaults.get("results_dir", base_defaults.results_dir)),
        preferred_execution_provider=str(defaults.get("preferred_execution_provider", base_defaults.preferred_execution_provider)),
        constraints=ConstraintSettings(
            enforce_constraints=bool(c_raw.get("enforce_constraints", base_defaults.constraints.enforce_constraints)),
            min_cosine=float(c_raw.get("min_cosine", base_defaults.constraints.min_cosine)),
            max_latency_ms=(
                None
                if ("max_latency_ms" in c_raw and c_raw["max_latency_ms"] is None)
                else float(c_raw.get("max_latency_ms", base_defaults.constraints.max_latency_ms))
            ),
        ),
        benchmark=BenchmarkSettings(
            warmup_iterations=int(b_raw.get("warmup_iterations", base_defaults.benchmark.warmup_iterations)),
            measured_iterations=int(b_raw.get("measured_iterations", base_defaults.benchmark.measured_iterations)),
            fidelity_samples=int(b_raw.get("fidelity_samples", base_defaults.benchmark.fidelity_samples)),
            seed=int(b_raw.get("seed", base_defaults.benchmark.seed)),
            isolated_rss_warmup=int(b_raw.get("isolated_rss_warmup", base_defaults.benchmark.isolated_rss_warmup)),
            isolated_rss_iters=int(b_raw.get("isolated_rss_iters", base_defaults.benchmark.isolated_rss_iters)),
        ),
        prompts=PromptSettings(
            objective=str(defaults.get("objective", base_defaults.prompts.objective)),
            max_chars=int(p_raw.get("max_chars", base_defaults.prompts.max_chars)),
            max_history_entries=int(p_raw.get("max_history_entries", base_defaults.prompts.max_history_entries)),
            max_notes=int(p_raw.get("max_notes", base_defaults.prompts.max_notes)),
            tiny_graph_max_nodes=int(p_raw.get("tiny_graph_max_nodes", base_defaults.prompts.tiny_graph_max_nodes)),
            tiny_model_gflops=float(p_raw.get("tiny_model_gflops", base_defaults.prompts.tiny_model_gflops)),
            heavy_model_gflops=float(p_raw.get("heavy_model_gflops", base_defaults.prompts.heavy_model_gflops)),
        ),
        providers=ProviderSettings(
            default_backend=str(pr_raw.get("default_backend", base_defaults.providers.default_backend)),
            request_timeout_s=float(pr_raw.get("request_timeout_s", base_defaults.providers.request_timeout_s)),
            max_transport_retries=int(pr_raw.get("max_transport_retries", base_defaults.providers.max_transport_retries)),
            retry_base_delay_s=float(pr_raw.get("retry_base_delay_s", base_defaults.providers.retry_base_delay_s)),
            retry_max_delay_s=float(pr_raw.get("retry_max_delay_s", base_defaults.providers.retry_max_delay_s)),
            presets=_parse_presets(pr_raw.get("presets") or {}),
            fallback_api_key_envs=tuple(
                str(k) for k in (pr_raw.get("fallback_api_key_envs") or base_defaults.providers.fallback_api_key_envs)
            ),
            outlines_default_model=str(
                pr_raw.get("outlines_default_model", base_defaults.providers.outlines_default_model)
            ),
        ),
        quantization=QuantizationSettings(
            default_static_target_hw=(hw[0], hw[1]) if len(hw) >= 2 else base_defaults.quantization.default_static_target_hw,
            dynamic_preprocess_attempts=tuple(
                bool(v) for v in (q_raw.get("dynamic_preprocess_attempts") or base_defaults.quantization.dynamic_preprocess_attempts)
            ),
            quantized_op_types=frozenset(
                str(t) for t in (q_raw.get("quantized_op_types") or base_defaults.quantization.quantized_op_types)
            ),
        ),
        telemetry=TelemetrySettings(
            source=str(t_raw.get("source", base_defaults.telemetry.source)),
            interval_s=float(t_raw.get("interval_s", base_defaults.telemetry.interval_s)),
            throttle_temp_c=float(t_raw.get("throttle_temp_c", base_defaults.telemetry.throttle_temp_c)),
            throttle_freq_drop=float(t_raw.get("throttle_freq_drop", base_defaults.telemetry.throttle_freq_drop)),
        ),
        deploy=DeploySettings(
            schema_version=int(d_raw.get("schema_version", base_defaults.deploy.schema_version)),
            trt_cache_dir=str(d_raw.get("trt_cache_dir", base_defaults.deploy.trt_cache_dir)),
        ),
    )


@lru_cache(maxsize=1)
def get_settings() -> CompilerSettings:
    """Return cached default CompilerSettings (cleared cleanly via reload_settings)."""
    return load_compiler_settings()


def reload_settings(config_path: Path | str | None = None) -> CompilerSettings:
    """Clear cached settings and reload from the given or default config path."""
    get_settings.cache_clear()
    if config_path is None:
        return get_settings()
    return load_compiler_settings(config_path)
