"""Targeted provider diagnostic: Swin-T and YOLOv8n (Old vs New GraphContext)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.llm.llm_client import resolve_provider_config
from compiler.llm.prompts import SYSTEM_PROMPT, allowlist_block, format_history_feedback, probe_hardware_summary, user_prompt as build_user_prompt
from compiler.schema_validate import SchemaError, validate_llm_proposal

MODELS = [
    ("swin_t", Path("experiments/models/swin_t.onnx")),
    ("yolov8n", Path("experiments/models/yolov8n.onnx")),
]
ATTEMPTS_PER_CONDITION = 3
MAX_TRANSPORT_RETRIES = 2


def _call_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat endpoint with transport retry handling."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "LLM-Neural-Compiler/1.0",
    }

    retries = 0
    last_status = None
    last_error = None
    for attempt in range(MAX_TRANSPORT_RETRIES + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                raw_body = resp.read().decode("utf-8")
                data = json.loads(raw_body)
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                return {
                    "api_success": True,
                    "http_status": resp.status,
                    "retries": retries,
                    "raw_response": content,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "error": None,
                }
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            last_error = f"HTTP {exc.code}: {exc.reason}"
            if exc.code in (429, 500, 502, 503, 504) and attempt < MAX_TRANSPORT_RETRIES:
                retries += 1
                retry_after = exc.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else (2.0 ** attempt)
                time.sleep(min(wait_s, 15.0))
                continue
            return {
                "api_success": False,
                "http_status": last_status,
                "retries": retries,
                "raw_response": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "error": last_error,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < MAX_TRANSPORT_RETRIES:
                retries += 1
                time.sleep(2.0 ** attempt)
                continue
            return {
                "api_success": False,
                "http_status": last_status,
                "retries": retries,
                "raw_response": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "error": last_error,
            }


def _evaluate_response(raw_response: str | None, api_result: dict[str, Any]) -> dict[str, Any]:
    """Parse JSON, validate schema, and classify any failure."""
    if not api_result["api_success"] or raw_response is None:
        status = api_result.get("http_status")
        cls = "http_429" if status == 429 else "transport_error"
        return {
            "json_parsed": False,
            "schema_valid": False,
            "allowlist_valid": False,
            "final_recommendation": None,
            "failure_classification": cls,
            "validation_error": api_result.get("error"),
        }

    try:
        parsed = json.loads(raw_response)
    except Exception as exc:
        return {
            "json_parsed": False,
            "schema_valid": False,
            "allowlist_valid": False,
            "final_recommendation": None,
            "failure_classification": "json_parse_error",
            "validation_error": str(exc),
        }

    try:
        validated = validate_llm_proposal(parsed)
    except SchemaError as exc:
        msg = str(exc)
        cls = "allowlist_failure" if "allowlist" in msg.lower() or "strategy" in msg.lower() else "schema_failure"
        return {
            "json_parsed": True,
            "schema_valid": cls != "schema_failure",
            "allowlist_valid": cls != "allowlist_failure",
            "final_recommendation": None,
            "failure_classification": cls,
            "validation_error": msg,
        }

    return {
        "json_parsed": True,
        "schema_valid": True,
        "allowlist_valid": True,
        "final_recommendation": validated,
        "failure_classification": "valid",
        "validation_error": None,
    }


def _build_old_prompt(summary: Any) -> str:
    legacy = {
        "source": summary.source,
        "sha256": summary.sha256,
        "opset": summary.opset,
        "ir_version": summary.ir_version,
        "producer": summary.producer,
        "node_count": summary.node_count,
        "op_counts": summary.op_counts,
        "param_count": summary.param_count,
        "initializer_bytes": summary.initializer_bytes,
        "estimated_flops": summary.estimated_flops,
        "inputs": summary.inputs,
        "outputs": summary.outputs,
        "notes": list(summary.notes[:3]),
    }
    hist = format_history_feedback(None, limit=5, model_sha256=summary.sha256)
    return (
        f"{allowlist_block()}\n\n"
        f"Target Hardware: {probe_hardware_summary()}\n"
        f"Objective: Minimize P95 inference latency under 80 ms while preserving accuracy (cosine_similarity >= 0.99)\n\n"
        f"Graph summary JSON:\n{json.dumps(legacy, indent=2)}\n\n"
        f"{hist}\n\n"
        "Respond with a single JSON object conforming strictly to the schema."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run targeted provider diagnostic on Swin-T and YOLOv8n")
    parser.add_argument("--provider", default="gemini", help="Provider preset or custom OpenAI-compatible name")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    try:
        base_url, model_name, api_key = resolve_provider_config(
            args.provider,
            model=args.model,
            base_url=args.base_url,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for model_key, model_path in MODELS:
        graph_summary = summarize_graph(load_graph(model_path))
        old_prompt = _build_old_prompt(graph_summary)
        new_prompt = build_user_prompt(graph_summary, history_feedback=None)

        for context_type, user_prompt in [("old_context", old_prompt), ("new_graph_context", new_prompt)]:
            valid_count = 0
            http_429_count = 0
            schema_fail_count = 0
            allowlist_fail_count = 0

            for attempt_idx in range(1, ATTEMPTS_PER_CONDITION + 1):
                api_res = _call_chat(
                    SYSTEM_PROMPT,
                    user_prompt,
                    base_url=base_url,
                    api_key=api_key,
                    model=model_name,
                )
                eval_res = _evaluate_response(api_res["raw_response"], api_res)

                cls = eval_res["failure_classification"]
                if cls == "valid":
                    valid_count += 1
                elif cls == "http_429":
                    http_429_count += 1
                elif cls in ("schema_failure", "json_parse_error"):
                    schema_fail_count += 1
                elif cls == "allowlist_failure":
                    allowlist_fail_count += 1

                records.append({
                    "model": model_key,
                    "model_path": str(model_path),
                    "context_type": context_type,
                    "attempt": attempt_idx,
                    "prompt_chars": len(user_prompt),
                    "prompt_tokens": api_res["prompt_tokens"],
                    "completion_tokens": api_res["completion_tokens"],
                    "api_model": model_name,
                    "api_success": api_res["api_success"],
                    "http_status": api_res["http_status"],
                    "retries": api_res["retries"],
                    "raw_response": api_res["raw_response"],
                    "json_parsed": eval_res["json_parsed"],
                    "schema_valid": eval_res["schema_valid"],
                    "allowlist_valid": eval_res["allowlist_valid"],
                    "final_recommendation": eval_res["final_recommendation"],
                    "failure_classification": cls,
                    "validation_error": eval_res["validation_error"],
                })
                print(
                    f"[{model_key} | {context_type} | attempt {attempt_idx}/{ATTEMPTS_PER_CONDITION}] "
                    f"status={api_res['http_status']} cls={cls} retries={api_res['retries']}"
                )

            summary_rows.append({
                "model": model_key,
                "context": context_type,
                "valid": valid_count,
                "attempts": ATTEMPTS_PER_CONDITION,
                "http_429": http_429_count,
                "schema_failures": schema_fail_count,
                "allowlist_failures": allowlist_fail_count,
                "prompt_chars": len(user_prompt),
            })

    out_path = Path(args.out or f"experiments/results/diagnostic_{args.provider.strip().lower()}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "experiment": f"targeted_{args.provider.strip().lower()}_diagnostic",
                "provider": args.provider,
                "api_model": model_name,
                "temperature": 0.0,
                "summary": summary_rows,
                "attempts": records,
            },
            indent=2,
        )
    )
    print(f"\nSaved raw records to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
