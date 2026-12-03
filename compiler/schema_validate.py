"""Validate compiler JSON against the checked-in schemas.

jsonschema is optional. The allowlist and required fields are enforced here
even when the extra package is missing, so tests stay honest on a bare venv.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from compiler.strategies import (
    ALLOWED_PASS_NAMES,
    ALLOWED_STRATEGY_NAMES,
    proposal_json_schema,
    search_space,
    validate_passes,
    validate_strategy_config,
)

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"
LLM_PROPOSAL_SCHEMA_PATH = SCHEMA_DIR / "llm-proposal.schema.json"
RUN_RESULT_SCHEMA_PATH = SCHEMA_DIR / "run-result.schema.json"


class SchemaError(ValueError):
    """JSON does not match a compiler schema."""


def load_schema(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_schema_consistency() -> None:
    """Raise SchemaError if schemas/llm-proposal.schema.json drifts from compiler/strategies.py."""
    on_disk = load_schema(LLM_PROPOSAL_SCHEMA_PATH)
    expected = proposal_json_schema(require_config=True)
    if on_disk != expected:
        raise SchemaError(
            "schemas/llm-proposal.schema.json is out of date with compiler/strategies.py; "
            "regenerate it with `python -m compiler schema --write`"
        )


def _try_jsonschema(instance: dict[str, Any], schema: dict[str, Any]) -> None:
    try:
        import jsonschema
    except ImportError:
        return
    try:
        jsonschema.validate(instance=instance, schema=schema)
    except jsonschema.ValidationError as exc:
        raise SchemaError(f"schema violation: {exc.message}") from exc


def validate_llm_proposal(
    payload: dict[str, Any],
    *,
    require_config: bool = True,
    check_available: bool = True,
    allow_default_threads: bool = False,
    allow_ort_defaults: bool | None = None,
    include_int8_static: bool | None = True,
) -> dict[str, Any]:
    use_ort_defaults = allow_default_threads if allow_ort_defaults is None else allow_ort_defaults
    schema = load_schema(LLM_PROPOSAL_SCHEMA_PATH)
    enum = tuple(schema["properties"]["strategy"]["enum"])
    if enum != ALLOWED_STRATEGY_NAMES:
        raise SchemaError(
            f"schema enum {list(enum)} does not match ALLOWED_STRATEGY_NAMES {list(ALLOWED_STRATEGY_NAMES)}"
        )
    if "passes" in schema["properties"]:
        pass_enum = tuple(schema["properties"]["passes"]["items"]["enum"])
        if pass_enum != ALLOWED_PASS_NAMES:
            raise SchemaError(
                f"schema passes enum {list(pass_enum)} does not match ALLOWED_PASS_NAMES {list(ALLOWED_PASS_NAMES)}"
            )
    required = [key for key in schema.get("required", []) if require_config or key != "config"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise SchemaError(f"LLM proposal missing fields: {missing}")
    extra = [key for key in payload if key not in schema.get("properties", {})]
    if extra:
        raise SchemaError(f"LLM proposal has unknown fields: {extra}")
    strategy = payload.get("strategy")
    if strategy not in ALLOWED_STRATEGY_NAMES:
        raise SchemaError(
            f"strategy {strategy!r} is not allowlisted; allowed={list(ALLOWED_STRATEGY_NAMES)}"
        )
    if "passes" in payload and payload["passes"] is not None:
        try:
            validate_passes(payload["passes"])
        except ValueError as exc:
            raise SchemaError(str(exc)) from exc
    cfg = payload.get("config")
    if require_config and not isinstance(cfg, dict):
        raise SchemaError("config object is required for LLM proposals")
    if cfg is not None:
        if not isinstance(cfg, dict):
            raise SchemaError("config must be a JSON object")
        try:
            validate_strategy_config(
                cfg,
                check_available=check_available,
                allow_default_threads=use_ort_defaults,
                include_int8_static=include_int8_static,
            )
        except ValueError as exc:
            raise SchemaError(str(exc)) from exc
    rationale = payload.get("rationale")
    source = payload.get("source")
    if not isinstance(rationale, str) or not rationale.strip():
        raise SchemaError("rationale must be a non-empty string")
    if not isinstance(source, str) or not source.strip():
        raise SchemaError("source must be a non-empty string")
    if not use_ort_defaults:
        check_schema = schema if require_config else {**schema, "required": required}
        _try_jsonschema(payload, check_schema)
    return payload


def validate_run_result(payload: dict[str, Any]) -> dict[str, Any]:
    schema = load_schema(RUN_RESULT_SCHEMA_PATH)
    required = schema.get("required", [])
    missing = [key for key in required if key not in payload]
    if missing:
        raise SchemaError(f"run result missing fields: {missing}")
    if payload.get("schema_version") != 1:
        raise SchemaError(f"unsupported schema_version {payload.get('schema_version')!r}")
    backend = payload.get("backend")
    allowed_backends = schema["properties"]["backend"].get("enum", ["ort_cpu", "tensorrt"])
    if backend not in allowed_backends:
        raise SchemaError(f"backend {backend!r} is not in {allowed_backends}")
    compile_block = payload.get("compile")
    if not isinstance(compile_block, dict) or "ok" not in compile_block:
        raise SchemaError("compile.ok is required")
    if not isinstance(compile_block["ok"], bool):
        raise SchemaError("compile.ok must be a boolean")
    if compile_block["ok"] is True:
        bench = payload.get("benchmark")
        skip = payload.get("skip")
        if skip:
            raise SchemaError("successful compile must not set skip")
        if not isinstance(bench, dict):
            raise SchemaError("successful compile requires a benchmark object")
        latency = bench.get("latency_ms") or {}
        mean = latency.get("mean")
        if not isinstance(mean, (int, float)) or mean <= 0:
            raise SchemaError("successful compile must record a positive mean latency; do not invent FPS")
    _try_jsonschema(payload, schema)
    return payload
