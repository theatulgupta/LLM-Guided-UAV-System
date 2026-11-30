"""Controlled Old-Context vs. New GraphContext ablation runner supporting Gemini, Ollama, and Groq."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.llm.llm_client import (
    HostedStructuredLlmClient,
    _extract_json_object,
    _openai_compatible_chat,
    _read_dotenv_var,
    proposal_from_dict,
)
from compiler.llm.prompts import (
    SYSTEM_PROMPT,
    allowlist_block,
    format_history_feedback,
    probe_hardware_summary,
    user_prompt,
)
from compiler.llm.recommendation_engine import recommend_strategy
from compiler.pipeline import compile_and_benchmark
from compiler.strategies import get_strategy


def _resolve_provider_config(provider: str, model_arg: str, base_url_arg: str) -> tuple[str, str, str]:
    # Resolve base_url, model, and api_key for gemini, ollama, or groq.
    prov = provider.strip().lower()
    if prov == "ollama":
        base_url = base_url_arg or os.environ.get("NNC_LLM_BASE_URL", "http://192.168.0.100:11434/v1")
        model = model_arg or os.environ.get("NNC_LLM_MODEL", "qwen3:8b")
        api_key = os.environ.get("NNC_LLM_API_KEY", "ollama")
        return base_url, model, api_key
    if prov == "groq":
        base_url = base_url_arg or os.environ.get("NNC_LLM_BASE_URL", "https://api.groq.com/openai/v1")
        model = model_arg or os.environ.get("NNC_LLM_MODEL", "qwen/qwen3.8-27b")
        api_key = _read_dotenv_var("GROQ_API_KEY") or _read_dotenv_var("NNC_LLM_API_KEY") or ""
        if not api_key:
            raise RuntimeError("Missing GROQ_API_KEY in environment or .env.")
        return base_url, model, api_key
    # Default: gemini OpenAI-compatible endpoint.
    base_url = base_url_arg or os.environ.get(
        "NNC_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    model = model_arg or os.environ.get("NNC_LLM_MODEL", "gemini-flash-lite-latest")
    api_key = (
        _read_dotenv_var("GEMINI_API_KEY")
        or _read_dotenv_var("GOOGLE_API_KEY")
        or _read_dotenv_var("NNC_LLM_API_KEY")
        or ""
    )
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in environment or .env.")
    return base_url, model, api_key


class OldContextClient:
    name = "structured_api_old_ctx"

    def __init__(self, *, model: str, base_url: str, api_key: str) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.last_prompt_chars = 0
        self.rate_limit_hits = 0

    def propose(self, summary, *, history_feedback=None):
        # Construct the legacy 13-key flat GraphSummary prompt.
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
        hist = format_history_feedback(history_feedback, limit=5, model_sha256=summary.sha256)
        prompt = (
            f"{allowlist_block()}\n\n"
            f"Target Hardware: {probe_hardware_summary()}\n"
            f"Objective: Minimize P95 inference latency under 80 ms while preserving accuracy (cosine_similarity >= 0.99)\n\n"
            f"Graph summary JSON:\n{json.dumps(legacy, indent=2)}\n\n"
            f"{hist}\n\n"
            "Respond with a single JSON object conforming strictly to the schema."
        )
        if "qwen3" in self.model.lower():
            prompt = f"{prompt}\n/no_think"
        self.last_prompt_chars = len(prompt)
        t0 = time.perf_counter()
        raw, usage = _openai_compatible_chat(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            system_msg=SYSTEM_PROMPT,
            user_msg=prompt,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        self.rate_limit_hits += int(usage.get("_rate_limits", 0))
        parsed = _extract_json_object(raw)
        parsed.setdefault("source", self.name)
        return proposal_from_dict(parsed, raw_reply=raw, decision_ms=(time.perf_counter() - t0) * 1000.0)


class NewContextClient(HostedStructuredLlmClient):
    name = "structured_api_new_ctx"

    def __init__(self, *, model: str, base_url: str, api_key: str) -> None:
        super().__init__(model=model, base_url=base_url, api_key=api_key)
        self.last_prompt_chars = 0
        self.rate_limit_hits = 0

    def propose(self, summary, *, history_feedback=None):
        # Construct the compact topology-aware GraphContext prompt.
        prompt = user_prompt(summary, history_feedback=history_feedback)
        if "qwen3" in self.model.lower():
            prompt = f"{prompt}\n/no_think"
        self.last_prompt_chars = len(prompt)
        t0 = time.perf_counter()
        raw, usage = _openai_compatible_chat(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            system_msg=SYSTEM_PROMPT,
            user_msg=prompt,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        self.rate_limit_hits += int(usage.get("_rate_limits", 0))
        parsed = _extract_json_object(raw)
        parsed.setdefault("source", self.name)
        return proposal_from_dict(parsed, raw_reply=raw, decision_ms=(time.perf_counter() - t0) * 1000.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled Old vs New GraphContext ablation")
    parser.add_argument("--provider", default=os.environ.get("NNC_ABLATION_PROVIDER", "gemini"), choices=("gemini", "ollama", "groq"))
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--sleep", type=float, default=2.0)
    parser.add_argument("--out", default="experiments/results/ablation_old_vs_new_context.json")
    args = parser.parse_args()

    base_url, llm_model, api_key = _resolve_provider_config(args.provider, args.model, args.base_url)

    # Run a 1-call preflight check on tiny_cnn.onnx before starting the 4-model loop.
    preflight_summary = summarize_graph(load_graph(Path("fixtures/tiny_cnn.onnx")))
    preflight_client = NewContextClient(model=llm_model, base_url=base_url, api_key=api_key)
    preflight_rec = recommend_strategy(preflight_summary, client=preflight_client, fallback_on_error=False)
    if preflight_rec.fallback_triggered:
        raise RuntimeError(f"Preflight failed on tiny_cnn.onnx with {llm_model} at {base_url}")
    print(f"[preflight OK] provider={args.provider} model={llm_model} strategy={preflight_rec.strategy.name}", flush=True)

    models = [
        ("mobilenet_v3_small", "experiments/models/mobilenet_v3_small.onnx", "experiments/results/rq2_mobilenet_v3_small.json"),
        ("efficientnet_b0", "experiments/models/efficientnet_b0.onnx", "experiments/results/rq2_efficientnet_b0.json"),
        ("swin_t", "experiments/models/swin_t.onnx", "experiments/results/rq2_swin_t.json"),
        ("yolov8n", "experiments/models/yolov8n.onnx", None),
    ]

    all_results = []
    for name, mpath, rq2_path in models:
        oracle_p95 = None
        if rq2_path and Path(rq2_path).is_file():
            oracle_p95 = json.loads(Path(rq2_path).read_text())["methods"]["oracle"]["latency_ms"]

        summary = summarize_graph(load_graph(Path(mpath)))
        row = {
            "model": name,
            "llm_model": llm_model,
            "sha256": summary.sha256,
            "oracle_p95_ms": oracle_p95,
            "conditions": {},
        }

        ort_rec = compile_and_benchmark(
            Path(mpath), strategy_obj=get_strategy("ort_all"), check_fidelity=True, warmup=5, iters=20, results_dir=None
        )
        pool_p95s = [ort_rec["benchmark"]["latency_ms"]["p95"]] if ort_rec["compile"]["ok"] else []

        for cond_name, client in [
            ("old_context", OldContextClient(model=llm_model, base_url=base_url, api_key=api_key)),
            ("new_graph_context", NewContextClient(model=llm_model, base_url=base_url, api_key=api_key)),
        ]:
            history = []
            valid_count = 0
            compile_ok_count = 0
            best_p95 = float("inf")
            best_mean = float("inf")
            best_rss = None
            prompt_chars_list = []

            for _shot in range(3):
                if args.sleep > 0:
                    time.sleep(args.sleep)
                rec_obj = recommend_strategy(summary, client=client, history_feedback=history, fallback_on_error=True)
                prompt_chars_list.append(client.last_prompt_chars)
                if not rec_obj.fallback_triggered:
                    valid_count += 1
                bench_rec = compile_and_benchmark(
                    Path(mpath),
                    strategy_obj=rec_obj.strategy,
                    check_fidelity=True,
                    warmup=5,
                    iters=20,
                    results_dir=None,
                )
                bench_rec["strategy"] = rec_obj.to_dict()
                history.append(bench_rec)
                if bench_rec["compile"]["ok"]:
                    compile_ok_count += 1
                    p95 = bench_rec["benchmark"]["latency_ms"]["p95"]
                    mean = bench_rec["benchmark"]["latency_ms"]["mean"]
                    rss = bench_rec["benchmark"].get("peak_rss_mb")
                    pool_p95s.append(p95)
                    if p95 < best_p95:
                        best_p95 = p95
                        best_mean = mean
                        best_rss = rss

            regret = ((best_p95 - oracle_p95) / oracle_p95) if (oracle_p95 and best_p95 < float("inf")) else None
            row["conditions"][cond_name] = {
                "prompt_chars_mean": round(sum(prompt_chars_list) / len(prompt_chars_list), 1),
                "valid_rate": valid_count / 3.0,
                "api_rate_limit_retries": client.rate_limit_hits,
                "compile_ok_rate": compile_ok_count / 3.0,
                "best_mean_ms": best_mean if best_mean < float("inf") else None,
                "best_p95_ms": best_p95 if best_p95 < float("inf") else None,
                "peak_rss_mb": best_rss,
                "oracle_regret": regret,
            }

        best_pool = min(pool_p95s) if pool_p95s else None
        for cond_name in ("old_context", "new_graph_context"):
            bp95 = row["conditions"][cond_name]["best_p95_ms"]
            row["conditions"][cond_name]["pool_regret"] = (
                max(0.0, (bp95 - best_pool) / best_pool) if (best_pool and bp95 is not None) else None
            )
            c = row["conditions"][cond_name]
            print(
                f"{name:18s} | {cond_name:18s} | valid={c['valid_rate']:.2f} | "
                f"compile_ok={c['compile_ok_rate']:.2f} | p95={c['best_p95_ms']:.2f}ms | pool_reg={c['pool_regret']:.3f}",
                flush=True,
            )

        all_results.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
