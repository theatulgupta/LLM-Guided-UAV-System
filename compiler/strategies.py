"""Allowlisted compile strategies. LLM output is rejected if it leaves this set."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
from typing import Any, Literal

from nnc.backends.ort_cpu import from_ort_provider, to_ort_provider

OrtGraphOpt = Literal["disable", "basic", "extended", "all"]
ExecutionProvider = Literal[
    "CPUExecutionProvider",
    "XNNPACKExecutionProvider",
    "CUDAExecutionProvider",
    "TensorRTExecutionProvider",
]
PrecisionMode = Literal["fp32", "int8_dynamic", "int8_static", "fp16"]
ExecutionMode = Literal["sequential", "parallel"]
PassName = Literal[
    "onnx_shape_infer",
    "eliminate_nop_nodes",
    "fuse_bn_into_conv",
    "exclude_sensitive_quant_nodes",
]

CONFIG_FIELDS: tuple[str, ...] = (
    "execution_provider",
    "graph_optimization_level",
    "precision",
    "execution_mode",
    "intra_op_num_threads",
    "inter_op_num_threads",
    "enable_mem_pattern",
)

ALLOWED_GRAPH_OPT_LEVELS: tuple[OrtGraphOpt, ...] = ("disable", "basic", "extended", "all")
ALLOWED_EXECUTION_PROVIDERS: tuple[ExecutionProvider, ...] = (
    "CPUExecutionProvider",
    "XNNPACKExecutionProvider",
    "CUDAExecutionProvider",
    "TensorRTExecutionProvider",
)
GPU_EXECUTION_PROVIDERS: tuple[ExecutionProvider, ...] = (
    "CUDAExecutionProvider",
    "TensorRTExecutionProvider",
)
ALLOWED_PRECISIONS: tuple[PrecisionMode, ...] = ("fp32", "int8_dynamic", "int8_static", "fp16")
ALLOWED_SEARCH_PRECISIONS: tuple[str, ...] = ("fp32", "int8_dynamic", "int8_static")
ALLOWED_EXECUTION_MODES: tuple[ExecutionMode, ...] = ("sequential", "parallel")
ALLOWED_INTRA_OP_THREADS: tuple[int, ...] = (1, 2, 4, 8)
ALLOWED_INTER_OP_THREADS: tuple[int, ...] = (1, 2)
ALLOWED_ENABLE_MEM_PATTERN: tuple[bool, ...] = (True, False)
ALLOWED_PASS_NAMES: tuple[str, ...] = (
    "onnx_shape_infer",
    "eliminate_nop_nodes",
    "fuse_bn_into_conv",
    "exclude_sensitive_quant_nodes",
)
ORT_DEFAULT_THREADS = 0
CALIBRATION_ENV = "NNC_CALIBRATION_DIR"


def strategy_name_for_level(opt: str) -> str:
    """Return canonical preset name matching a graph optimization level."""
    return "baseline" if opt == "disable" else f"ort_{opt}"


def config_key(config: dict[str, Any]) -> str:
    """Compute a stable canonical JSON identity across allowed configuration dimensions."""
    return json.dumps({k: config.get(k) for k in CONFIG_FIELDS}, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class Strategy:
    name: str
    description: str
    ort_graph_opt: OrtGraphOpt
    passes: tuple[str, ...]
    execution_provider: ExecutionProvider = "CPUExecutionProvider"
    precision: PrecisionMode = "fp32"
    execution_mode: ExecutionMode = "sequential"
    intra_op_num_threads: int = 0
    inter_op_num_threads: int = 0
    enable_mem_pattern: bool = True
    canonicalized: tuple[str, ...] = ()

    def config_dict(self) -> dict[str, Any]:
        return {
            "execution_provider": self.execution_provider,
            "graph_optimization_level": self.ort_graph_opt,
            "precision": self.precision,
            "execution_mode": self.execution_mode,
            "intra_op_num_threads": self.intra_op_num_threads,
            "inter_op_num_threads": self.inter_op_num_threads,
            "enable_mem_pattern": self.enable_mem_pattern,
        }

    def config_key(self) -> str:
        """Return stable compact JSON identity for caching and deduplication."""
        return config_key(self.config_dict())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ALLOWED_STRATEGIES: dict[str, Strategy] = {
    "baseline": Strategy(
        name="baseline",
        description="ORT CPU FP32 with graph optimizations disabled (correctness baseline).",
        ort_graph_opt="disable",
        passes=(),
        execution_provider="CPUExecutionProvider",
        precision="fp32",
        execution_mode="sequential",
        intra_op_num_threads=0,
        inter_op_num_threads=0,
        enable_mem_pattern=True,
    ),
    "ort_basic": Strategy(
        name="ort_basic",
        description="ORT CPU FP32 with basic graph optimizations (constant folding, redundant node removal).",
        ort_graph_opt="basic",
        passes=("onnx_shape_infer",),
        execution_provider="CPUExecutionProvider",
        precision="fp32",
        execution_mode="sequential",
        intra_op_num_threads=0,
        inter_op_num_threads=0,
        enable_mem_pattern=True,
    ),
    "ort_extended": Strategy(
        name="ort_extended",
        description="ORT CPU FP32 with extended graph optimizations (complex operator fusions).",
        ort_graph_opt="extended",
        passes=("onnx_shape_infer",),
        execution_provider="CPUExecutionProvider",
        precision="fp32",
        execution_mode="sequential",
        intra_op_num_threads=0,
        inter_op_num_threads=0,
        enable_mem_pattern=True,
    ),
    "ort_all": Strategy(
        name="ort_all",
        description="ORT CPU FP32 with all graph optimizations enabled (including NCHWc layout).",
        ort_graph_opt="all",
        passes=("onnx_shape_infer",),
        execution_provider="CPUExecutionProvider",
        precision="fp32",
        execution_mode="sequential",
        intra_op_num_threads=0,
        inter_op_num_threads=0,
        enable_mem_pattern=True,
    ),
}

ALLOWED_STRATEGY_NAMES: tuple[str, ...] = tuple(ALLOWED_STRATEGIES)


def get_strategy(name: str) -> Strategy:
    from compiler.errors import UnknownStrategyError

    if name not in ALLOWED_STRATEGIES:
        raise UnknownStrategyError(name, ALLOWED_STRATEGY_NAMES)
    return ALLOWED_STRATEGIES[name]


def available_execution_providers() -> tuple[ExecutionProvider, ...]:
    """Return allowlisted execution providers actually supported by the installed ORT wheel."""
    try:
        import onnxruntime as ort

        installed = {from_ort_provider(p) for p in ort.get_available_providers()}
    except Exception:
        installed = {"CPUExecutionProvider"}
    supported = tuple(ep for ep in ALLOWED_EXECUTION_PROVIDERS if ep in installed)
    return supported or ("CPUExecutionProvider",)


def fp16_conversion_available() -> bool:
    """Return True if onnxconverter-common is importable for non-TRT FP16 conversion."""
    return importlib.util.find_spec("onnxconverter_common") is not None


def calibration_dir_from_env() -> Path | None:
    """Return configured calibration image directory from NNC_CALIBRATION_DIR if valid."""
    raw = os.environ.get(CALIBRATION_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_dir() else None


def calibration_images_from_env(limit: int = 32) -> list[Path] | None:
    """Return up to `limit` image paths from NNC_CALIBRATION_DIR if available."""
    folder = calibration_dir_from_env()
    if folder is None:
        return None
    imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    return imgs[:limit] or None


def available_precisions(
    execution_provider: str | None = None,
    *,
    include_int8_static: bool | None = True,
) -> tuple[PrecisionMode, ...]:
    """Return buildable precision modes for an execution provider."""
    if include_int8_static is None:
        include_int8_static = calibration_dir_from_env() is not None
    precs: list[PrecisionMode] = ["fp32", "int8_dynamic"]
    if execution_provider in GPU_EXECUTION_PROVIDERS:
        precs = ["fp32"]
        if execution_provider == "TensorRTExecutionProvider" or fp16_conversion_available():
            precs.append("fp16")
    if include_int8_static:
        precs.append("int8_static")
    return tuple(precs)


def search_space(
    *,
    available_only: bool = True,
    include_int8_static: bool | None = True,
    providers: Sequence[str] | None = None,
) -> dict[str, tuple[Any, ...]]:
    """Single source of truth for the multi-dimensional configuration allowlist."""
    eps = tuple(providers) if providers is not None else (
        available_execution_providers() if available_only else ALLOWED_EXECUTION_PROVIDERS
    )
    if providers is not None or any(ep in GPU_EXECUTION_PROVIDERS for ep in eps):
        precs_list: list[str] = []
        for ep in eps:
            for p in available_precisions(ep, include_int8_static=include_int8_static):
                if p not in precs_list:
                    precs_list.append(p)
        precs: tuple[Any, ...] = tuple(precs_list)
    else:
        base_precs = ALLOWED_SEARCH_PRECISIONS
        precs = base_precs if include_int8_static is not False else tuple(p for p in base_precs if p != "int8_static")
    return {
        "execution_provider": tuple(eps),
        "graph_optimization_level": ALLOWED_GRAPH_OPT_LEVELS,
        "precision": precs,
        "execution_mode": ALLOWED_EXECUTION_MODES,
        "intra_op_num_threads": ALLOWED_INTRA_OP_THREADS,
        "inter_op_num_threads": ALLOWED_INTER_OP_THREADS,
        "enable_mem_pattern": ALLOWED_ENABLE_MEM_PATTERN,
    }


def proposal_json_schema(
    *,
    available_only: bool = True,
    require_config: bool = True,
    include_int8_static: bool | None = True,
) -> dict[str, Any]:
    """Generate the JSON schema directly from search_space()."""
    space = search_space(available_only=available_only, include_int8_static=include_int8_static)
    req = ["strategy", "config", "rationale", "source"] if require_config else ["strategy", "rationale", "source"]
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "NNCLlmProposal",
        "type": "object",
        "required": req,
        "additionalProperties": False,
        "properties": {
            "strategy": {"type": "string", "enum": list(ALLOWED_STRATEGY_NAMES)},
            "passes": {
                "type": "array",
                "items": {"type": "string", "enum": list(ALLOWED_PASS_NAMES)},
            },
            "config": {
                "type": "object",
                "additionalProperties": False,
                "required": list(space),
                "properties": {
                    k: {"type": "boolean" if isinstance(v[0], bool) else ("integer" if isinstance(v[0], int) else "string"), "enum": list(v)}
                    for k, v in space.items()
                },
            },
            "rationale": {"type": "string", "minLength": 1},
            "source": {"type": "string", "minLength": 1},
        },
    }


def validate_passes(passes: Sequence[str] | None) -> tuple[str, ...]:
    """Validate and deduplicate an ordered sequence of allowlisted graph pass names."""
    if passes is None:
        return ()
    if isinstance(passes, (str, bytes)) or not isinstance(passes, Sequence):
        raise ValueError("passes must be a list or tuple of pass names")
    deduped: list[str] = []
    for item in passes:
        if not isinstance(item, str) or item not in ALLOWED_PASS_NAMES:
            raise ValueError(f"pass {item!r} is not allowlisted; allowed={list(ALLOWED_PASS_NAMES)}")
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def canonicalize_config(
    cfg: dict[str, Any],
    *,
    strategy_name: str | None = None,
) -> tuple[dict[str, Any], str, list[str]]:
    """Normalize cross-field contradictions and return (config, resolved_strategy_name, notes)."""
    c = dict(cfg)
    notes: list[str] = []
    if c.get("execution_provider") in GPU_EXECUTION_PROVIDERS:
        if c["intra_op_num_threads"] not in (0, 1):
            c["intra_op_num_threads"] = 1
            notes.append("intra_op normalized to 1 on GPU EP")
        if c["inter_op_num_threads"] not in (0, 1):
            c["inter_op_num_threads"] = 1
            notes.append("inter_op normalized to 1 on GPU EP")
    if c["execution_mode"] == "sequential" and c["inter_op_num_threads"] not in (0, 1):
        c["inter_op_num_threads"] = 1
        notes.append("inter_op ignored in sequential mode -> 1")
    if c["execution_mode"] == "parallel" and c["enable_mem_pattern"]:
        c["enable_mem_pattern"] = False
        notes.append("mem_pattern disabled in parallel mode -> False")
    expected = strategy_name_for_level(c["graph_optimization_level"])
    if strategy_name is not None and strategy_name != expected:
        notes.append(f"strategy {strategy_name!r} relabelled {expected!r}")
    return c, expected, notes


def validate_strategy_config(
    config: dict[str, Any],
    *,
    check_available: bool = True,
    allow_default_threads: bool = False,
    allow_ort_defaults: bool | None = None,
    include_int8_static: bool | None = True,
) -> dict[str, Any]:
    """Verify every dimension of a multi-dimensional strategy config is strictly allowlisted."""
    use_ort_defaults = allow_default_threads if allow_ort_defaults is None else allow_ort_defaults
    space = search_space(available_only=check_available, include_int8_static=include_int8_static)
    required = set(CONFIG_FIELDS)
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"strategy config missing fields: {missing}")
    extra = sorted(set(config) - required)
    if extra:
        raise ValueError(f"strategy config has unknown fields: {extra}")

    ep = config["execution_provider"]
    opt = config["graph_optimization_level"]
    prec = config["precision"]
    mode = config["execution_mode"]
    intra = config["intra_op_num_threads"]
    inter = config["inter_op_num_threads"]
    mem = config["enable_mem_pattern"]

    allowed_eps = available_execution_providers() if check_available else ALLOWED_EXECUTION_PROVIDERS
    if ep not in allowed_eps:
        raise ValueError(f"execution_provider {ep!r} is not available/allowlisted: {allowed_eps}")
    if opt not in ALLOWED_GRAPH_OPT_LEVELS:
        raise ValueError(f"graph_optimization_level {opt!r} not allowlisted: {ALLOWED_GRAPH_OPT_LEVELS}")
    if prec not in ALLOWED_PRECISIONS:
        raise ValueError(f"precision {prec!r} not allowlisted: {ALLOWED_PRECISIONS}")
    if prec == "fp16" and ep not in GPU_EXECUTION_PROVIDERS:
        raise ValueError(f"precision 'fp16' is outside the supported CPU search space {ALLOWED_SEARCH_PRECISIONS}")
    if check_available:
        avail_precs = available_precisions(ep, include_int8_static=include_int8_static)
        if prec not in avail_precs:
            raise ValueError(f"precision {prec!r} is not buildable on {ep!r}: allowed={avail_precs}")
    if mode not in ALLOWED_EXECUTION_MODES:
        raise ValueError(f"execution_mode {mode!r} not allowlisted: {ALLOWED_EXECUTION_MODES}")

    valid_intra = ((ORT_DEFAULT_THREADS,) + ALLOWED_INTRA_OP_THREADS) if use_ort_defaults else ALLOWED_INTRA_OP_THREADS
    valid_inter = ((ORT_DEFAULT_THREADS,) + ALLOWED_INTER_OP_THREADS) if use_ort_defaults else ALLOWED_INTER_OP_THREADS
    if not isinstance(intra, int) or isinstance(intra, bool) or intra not in valid_intra:
        raise ValueError(f"intra_op_num_threads {intra!r} not in {valid_intra}")
    if not isinstance(inter, int) or isinstance(inter, bool) or inter not in valid_inter:
        raise ValueError(f"inter_op_num_threads {inter!r} not in {valid_inter}")
    if not isinstance(mem, bool):
        raise ValueError(f"enable_mem_pattern must be bool, got {type(mem).__name__}")
    return dict(config)


def strategy_from_config(
    base_name: str,
    config: dict[str, Any],
    *,
    passes: Sequence[str] | None = None,
    check_available: bool = True,
    allow_default_threads: bool = False,
    allow_ort_defaults: bool | None = None,
    canonicalize: bool = True,
    include_int8_static: bool | None = True,
) -> Strategy:
    get_strategy(base_name)
    checked = validate_strategy_config(
        config,
        check_available=check_available,
        allow_default_threads=allow_default_threads,
        allow_ort_defaults=allow_ort_defaults,
        include_int8_static=include_int8_static,
    )
    if canonicalize:
        canon, resolved_name, notes = canonicalize_config(checked, strategy_name=base_name)
    else:
        canon, resolved_name, notes = dict(checked), base_name, []
    opt: OrtGraphOpt = canon["graph_optimization_level"]
    if passes is not None:
        resolved_passes = validate_passes(passes)
    else:
        resolved_passes = () if opt == "disable" else ("onnx_shape_infer",)
    label = (
        f"{resolved_name}[{canon['execution_provider']}|{opt}|{canon['precision']}|"
        f"{canon['execution_mode']}|intra={canon['intra_op_num_threads']}|"
        f"inter={canon['inter_op_num_threads']}|mem={int(canon['enable_mem_pattern'])}]"
    )
    return Strategy(
        name=resolved_name,
        description=label,
        ort_graph_opt=opt,
        passes=resolved_passes,
        execution_provider=canon["execution_provider"],
        precision=canon["precision"],
        execution_mode=canon["execution_mode"],
        intra_op_num_threads=canon["intra_op_num_threads"],
        inter_op_num_threads=canon["inter_op_num_threads"],
        enable_mem_pattern=canon["enable_mem_pattern"],
        canonicalized=tuple(notes),
    )


def strategy_from_saved(entry_or_cfg: dict[str, Any]) -> Strategy:
    """Reconstruct a Strategy from a saved run/benchmark dict, preserving ORT defaults."""
    if "config" in entry_or_cfg and isinstance(entry_or_cfg["config"], dict):
        cfg = dict(entry_or_cfg["config"])
        passes = entry_or_cfg.get("passes")
        name = str(entry_or_cfg.get("strategy") or entry_or_cfg.get("name") or strategy_name_for_level(cfg["graph_optimization_level"]))
    else:
        cfg = dict(entry_or_cfg)
        passes = None
        name = strategy_name_for_level(cfg["graph_optimization_level"])
    if name not in ALLOWED_STRATEGIES:
        name = strategy_name_for_level(cfg["graph_optimization_level"])
    return strategy_from_config(
        name,
        cfg,
        passes=passes,
        check_available=False,
        allow_default_threads=True,
        canonicalize=False,
    )


def enumerate_strategy_space(
    *,
    include_tensorrt: bool = False,
    include_fp16: bool = False,
    include_int8_static: bool = False,
    only_available_eps: bool = False,
    providers: Sequence[str] | None = None,
    canonical: bool = False,
) -> list[Strategy]:
    """Generate the closed, multi-dimensional allowlisted strategy universe."""

    if providers is not None:
        eps: list[ExecutionProvider] = list(providers)  # type: ignore[arg-type]
    elif only_available_eps:
        eps = [
            ep for ep in available_execution_providers() if ep != "TensorRTExecutionProvider"
        ]
    else:
        eps = ["CPUExecutionProvider", "XNNPACKExecutionProvider"]
    if include_tensorrt and "TensorRTExecutionProvider" not in eps:
        eps.append("TensorRTExecutionProvider")

    precs: list[PrecisionMode] = ["fp32", "int8_dynamic"]
    if include_int8_static:
        precs.append("int8_static")
    if include_fp16:
        precs.append("fp16")

    strategies: list[Strategy] = []
    seen_keys: set[str] = set()
    for ep, opt, prec, mode, intra, inter, mem in product(
        eps,
        ALLOWED_GRAPH_OPT_LEVELS,
        precs,
        ALLOWED_EXECUTION_MODES,
        ALLOWED_INTRA_OP_THREADS,
        ALLOWED_INTER_OP_THREADS,
        ALLOWED_ENABLE_MEM_PATTERN,
    ):
        if prec == "fp16" and ep not in GPU_EXECUTION_PROVIDERS:
            continue
        base_name = strategy_name_for_level(opt)
        cfg = {
            "execution_provider": ep,
            "graph_optimization_level": opt,
            "precision": prec,
            "execution_mode": mode,
            "intra_op_num_threads": intra,
            "inter_op_num_threads": inter,
            "enable_mem_pattern": mem,
        }
        strat = strategy_from_config(base_name, cfg, check_available=False)
        if canonical:
            key = strat.config_key()
            if key in seen_keys:
                continue
            seen_keys.add(key)
        strategies.append(strat)
    return strategies
