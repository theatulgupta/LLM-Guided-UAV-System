"""Modular OOP evaluation harness: sweep reference, ORT default, rules, random, categorical TPE, and LLM."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any

from compiler.config import get_settings
from compiler.evaluation.loop import best_so_far, measure_config, run_llm_loop
from compiler.graph.graph_loader import load_graph
from compiler.graph.graph_summary import summarize_graph
from compiler.llm.llm_client import HeuristicLlmClient, PromptRulesClient
from compiler.llm.recommendation_engine import recommend_strategy
from compiler.pipeline import DEFAULT_PIPELINE, CompilerPipeline
from compiler.strategies import (
    GPU_EXECUTION_PROVIDERS,
    Strategy,
    canonicalize_config,
    config_key,
    enumerate_strategy_space,
    get_strategy,
    strategy_from_config,
    strategy_name_for_level,
)


def compute_regret(chosen_ms: float, oracle_ms: float) -> float:
    """Compute signed normalized latency regret relative to the reference latency."""
    if oracle_ms <= 0 or not math.isfinite(chosen_ms) or not math.isfinite(oracle_ms):
        return 0.0
    return (chosen_ms - oracle_ms) / oracle_ms


def regret_or_none(chosen_ms: float | None, ref_ms: float | None) -> float | None:
    """Compute signed regret or return None when either latency is missing/non-finite."""
    if chosen_ms is None or ref_ms is None or ref_ms <= 0 or not math.isfinite(chosen_ms) or not math.isfinite(ref_ms):
        return None
    return (chosen_ms - ref_ms) / ref_ms


def _clean_float(val: float | None) -> float | None:
    if val is None:
        return None
    return float(val) if math.isfinite(val) else None


def select_best_candidate(
    records: list[dict[str, Any]],
    *,
    metric: str = "p95",
    enforce_constraints: bool = True,
) -> dict[str, Any] | None:
    """Return the lowest-latency compiled (and constraint-compliant if enforced) record, or None."""
    eligible: list[tuple[float, dict[str, Any]]] = []
    for rec in records:
        if not (rec.get("compile") or {}).get("ok"):
            continue
        if enforce_constraints:
            constraints = rec.get("constraints") or {}
            if rec.get("constraint_ok") is not True and constraints.get("ok") is not True:
                continue
        lat = ((rec.get("benchmark") or {}).get("latency_ms") or {}).get(metric)
        if isinstance(lat, (int, float)) and math.isfinite(float(lat)) and float(lat) > 0:
            eligible.append((float(lat), rec))
    if not eligible:
        return None
    eligible.sort(key=lambda pair: pair[0])
    return eligible[0][1]


def _space_dimensions(space: Sequence[Strategy]) -> dict[str, list[Any]]:
    dims: dict[str, list[Any]] = {}
    for strat in space:
        for key, val in strat.config_dict().items():
            bucket = dims.setdefault(key, [])
            if val not in bucket:
                bucket.append(val)
    return dims


class StrategyEvaluationCache:
    """Evaluates and memoizes repeated configuration measurements by canonical key (SRP)."""

    def __init__(
        self,
        model_path: Path,
        *,
        pipeline: CompilerPipeline | None = None,
        repeats: int = 1,
        warmup: int = 5,
        iters: int = 20,
        metric: str = "p95",
        enforce_constraints: bool = True,
        min_cosine: float = 0.99,
        max_latency_ms: float | None = None,
        seed: int = 0,
        measure_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model_path = model_path
        self.pipeline = pipeline or DEFAULT_PIPELINE
        self.repeats = repeats
        self.warmup = warmup
        self.iters = iters
        self.metric = metric
        self.enforce_constraints = enforce_constraints
        self.min_cosine = min_cosine
        self.max_latency_ms = max_latency_ms
        self.seed = seed
        self.measure_kwargs = dict(measure_kwargs or {})
        self._entries: dict[str, dict[str, Any]] = {}

    def _entry_key(self, strat: Strategy) -> str:
        canon, _, _ = canonicalize_config(strat.config_dict(), strategy_name=strat.name)
        return config_key(canon)

    def evaluate_uncached(self, strategy: Strategy, *, index: int | None = None) -> dict[str, Any]:
        """Measure a single Strategy via repeated evaluation without reading cache."""
        kwargs: dict[str, Any] = {
            "pipeline": self.pipeline,
            "repeats": self.repeats,
            "warmup": self.warmup,
            "iters": self.iters,
            "metric": self.metric,
            "check_fidelity": True,
            "min_cosine": self.min_cosine,
            "max_latency_ms": self.max_latency_ms,
            "seed": self.seed,
        }
        kwargs.update(self.measure_kwargs)
        meas = measure_config(self.model_path, strategy, **kwargs)
        if index is not None:
            meas["index"] = index
        return meas

    def evaluate_sweep(self, space: Sequence[Strategy]) -> list[dict[str, Any]]:
        """Exhaustively evaluate every Strategy in `space` and populate lookup cache."""
        results: list[dict[str, Any]] = []
        for idx, strat in enumerate(space):
            entry = self.evaluate_uncached(strat, index=idx)
            results.append(entry)
            self._entries[self._entry_key(strat)] = entry
        return results

    def lookup_or_eval(self, strat: Strategy) -> dict[str, Any]:
        """Return cached sweep measurement if present, otherwise evaluate and cache."""
        key = self._entry_key(strat)
        cached = self._entries.get(key)
        if cached is not None:
            return cached
        meas = self.evaluate_uncached(strat)
        self._entries[key] = meas
        return meas


class BaselineSuiteRunner:
    """Cohesive OOP runner comparing sweep reference against heuristics, rules, random/TPE, and LLM."""

    def __init__(
        self,
        model_path: Path,
        *,
        budget_evals: int = 12,
        warmup: int = 5,
        iters: int = 20,
        repeats: int = 1,
        metric: str = "p95",
        seed: int = 0,
        seeds: Sequence[int] | None = None,
        include_int8_static: bool = False,
        enforce_constraints: bool = True,
        min_cosine: float | None = None,
        max_latency_ms: float | None = None,
        llm_client: Any = None,
        llm_rounds: int = 3,
        remeasure_repeats: int = 1,
        canonical: bool = True,
        providers: Sequence[str] | None = None,
        measure_kwargs: dict[str, Any] | None = None,
        pipeline: CompilerPipeline | None = None,
    ) -> None:
        cfg = get_settings()
        self.model_path = model_path
        self.budget_evals = budget_evals
        self.warmup = warmup
        self.iters = iters
        self.repeats = repeats
        self.metric = metric
        self.seed = seed
        self.seeds = list(seeds) if seeds is not None else [seed]
        self.include_int8_static = include_int8_static
        self.enforce_constraints = enforce_constraints
        self.min_cosine = cfg.constraints.min_cosine if min_cosine is None else min_cosine
        self.max_latency_ms = max_latency_ms
        self.llm_client = llm_client
        self.llm_rounds = llm_rounds
        self.remeasure_repeats = max(0, int(remeasure_repeats))
        self.canonical = canonical
        self.providers = providers
        self.pipeline = pipeline or DEFAULT_PIPELINE

        self.measure_kwargs: dict[str, Any] = {
            "pipeline": self.pipeline,
            "repeats": repeats,
            "warmup": warmup,
            "iters": iters,
            "metric": metric,
            "min_cosine": self.min_cosine,
            "max_latency_ms": max_latency_ms,
            "seed": seed,
        }
        self.measure_kwargs.update(measure_kwargs or {})

        gpu_in_space = bool(providers) and any(p in GPU_EXECUTION_PROVIDERS for p in providers or ())
        self.space = enumerate_strategy_space(
            include_tensorrt=False,
            include_fp16=gpu_in_space,
            include_int8_static=include_int8_static,
            only_available_eps=(providers is None),
            providers=providers,
            canonical=canonical,
        )
        self.raw_space_size = len(
            enumerate_strategy_space(
                include_tensorrt=False,
                include_fp16=gpu_in_space,
                include_int8_static=include_int8_static,
                only_available_eps=(providers is None),
                providers=providers,
                canonical=False,
            )
        )
        self.cache = StrategyEvaluationCache(
            model_path,
            pipeline=self.pipeline,
            repeats=repeats,
            warmup=warmup,
            iters=iters,
            metric=metric,
            enforce_constraints=enforce_constraints,
            min_cosine=self.min_cosine,
            max_latency_ms=max_latency_ms,
            seed=seed,
            measure_kwargs=measure_kwargs,
        )

    def _is_eligible(self, meas: dict[str, Any]) -> bool:
        if not meas.get("compile_ok"):
            return False
        if self.enforce_constraints and meas.get("constraint_ok") is not True:
            return False
        val = meas.get("value_ms")
        return isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0

    def _method_summary(
        self,
        picks: list[dict[str, Any]],
        *,
        cost_s: float,
        evals: int,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        eligible = [p for p in picks if self._is_eligible(p)]
        best = min(eligible, key=lambda p: float(p["value_ms"])) if eligible else None
        entry: dict[str, Any] = {
            "config": best["config"] if best else (picks[0]["config"] if picks else None),
            "passes": best["passes"] if best else (picks[0]["passes"] if picks else []),
            "search_latency_ms": float(best["value_ms"]) if best else None,
            "latency_ms": float(best["value_ms"]) if best else None,
            "eligible_found": best is not None,
            "evals": evals,
            "configs_measured": evals,
            "search_time_s": cost_s,
            "cost_s": cost_s,
            "simulated_eval_time_s": sum(float(p.get("simulated_eval_s", 0.0)) for p in picks),
            "best_so_far_ms": best_so_far(picks),
            "fidelity": best.get("fidelity") if best else (picks[0].get("fidelity") if picks else None),
        }
        if extra:
            entry.update(extra)
        return entry

    def _seeded_summary(
        self,
        runs: list[dict[str, Any]],
        *,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        per_seed: list[dict[str, Any]] = []
        for run in runs:
            picks = run["picks"]
            eligible = [p for p in picks if self._is_eligible(p)]
            best = min(eligible, key=lambda p: float(p["value_ms"])) if eligible else None
            per_seed.append(
                {
                    "seed": run["seed"],
                    "config": best["config"] if best else None,
                    "passes": best["passes"] if best else [],
                    "search_latency_ms": float(best["value_ms"]) if best else None,
                    "latency_ms": float(best["value_ms"]) if best else None,
                    "evals": len(picks),
                    "unique_evals": len({config_key(p["config"]) for p in picks}),
                    "cost_s": sum(float(p.get("measure_s", 0.0)) for p in picks),
                    "simulated_eval_time_s": sum(float(p.get("simulated_eval_s", 0.0)) for p in picks),
                    "best_so_far_ms": best_so_far(picks),
                    "build_failures": sum(1 for p in picks if not p.get("compile_ok")),
                    "fidelity_violations": sum(
                        1 for p in picks if p.get("compile_ok") and p.get("constraint_ok") is not True
                    ),
                    "fidelity": best.get("fidelity") if best else None,
                }
            )
        valid = [p for p in per_seed if p["search_latency_ms"] is not None]
        valid.sort(key=lambda p: float(p["search_latency_ms"]))
        rep = valid[len(valid) // 2] if valid else None
        cost_med = statistics.median([p["cost_s"] for p in per_seed]) if per_seed else 0.0
        sim_med = statistics.median([p["simulated_eval_time_s"] for p in per_seed]) if per_seed else 0.0
        entry: dict[str, Any] = {
            "config": rep["config"] if rep else None,
            "passes": rep["passes"] if rep else [],
            "search_latency_ms": rep["search_latency_ms"] if rep else None,
            "latency_ms": rep["search_latency_ms"] if rep else None,
            "representative_seed": rep["seed"] if rep else None,
            "eligible_found": rep is not None,
            "evals": max((p["evals"] for p in per_seed), default=0),
            "configs_measured": max((p["evals"] for p in per_seed), default=0),
            "search_time_s": cost_med,
            "cost_s": cost_med,
            "simulated_eval_time_s": sim_med,
            "best_so_far_ms": rep["best_so_far_ms"] if rep else [],
            "per_seed": per_seed,
            "fidelity": rep["fidelity"] if rep else None,
        }
        if extra:
            entry.update(extra)
        return entry

    def _run_sweep(self) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
        t0 = time.perf_counter()
        sweep_results = self.cache.evaluate_sweep(self.space)
        elapsed_s = time.perf_counter() - t0
        eligible = [r for r in sweep_results if self._is_eligible(r)]
        if not eligible:
            raise RuntimeError(f"No valid constraint-compliant strategy compiled for {self.model_path}")
        winner = min(eligible, key=lambda r: float(r["value_ms"]))
        return winner, elapsed_s, sweep_results

    def _run_random_search(self) -> dict[str, Any]:
        runs: list[dict[str, Any]] = []
        n_sample = min(self.budget_evals, len(self.space))
        for s in self.seeds:
            rng = random.Random(s)
            picks = [self.cache.lookup_or_eval(strat) for strat in rng.sample(self.space, n_sample)]
            runs.append({"seed": s, "picks": picks})
        return self._seeded_summary(runs)

    def _run_bayesian_search(self) -> dict[str, Any]:
        dims = _space_dimensions(self.space)
        n_trials = min(self.budget_evals, len(self.space))
        runs: list[dict[str, Any]] = []
        kind = "optuna_tpe"
        for s in self.seeds:
            picks: list[dict[str, Any]] = []
            try:
                import optuna

                optuna.logging.set_verbosity(optuna.logging.WARNING)
                study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=s))

                def _objective(trial: optuna.Trial) -> float:
                    raw_cfg = {k: trial.suggest_categorical(k, vals) for k, vals in dims.items()}
                    canon_cfg, resolved_name, _ = canonicalize_config(
                        raw_cfg,
                        strategy_name=strategy_name_for_level(raw_cfg["graph_optimization_level"]),
                    )
                    strat = strategy_from_config(
                        resolved_name,
                        canon_cfg,
                        check_available=False,
                    )
                    meas = self.cache.lookup_or_eval(strat)
                    picks.append(meas)
                    return float(meas["value_ms"]) if self._is_eligible(meas) else 1e9

                study.optimize(_objective, n_trials=n_trials)
            except ImportError:
                kind = "random_fallback_no_optuna"
                rng = random.Random(10_000 + s)
                picks = [self.cache.lookup_or_eval(st) for st in rng.sample(self.space, n_trials)]
            runs.append({"seed": s, "picks": picks})
        return self._seeded_summary(runs, extra={"kind": kind})

    def _remeasure_picks(
        self,
        sweep_winner: dict[str, Any],
        methods: dict[str, Any],
    ) -> dict[str, Any]:
        picks_by_key: dict[str, dict[str, Any]] = {
            config_key(sweep_winner["config"]): {
                "config": sweep_winner["config"],
                "passes": sweep_winner["passes"],
            }
        }
        for entry in methods.values():
            candidates = entry.get("per_seed") or [{"config": entry.get("config"), "passes": entry.get("passes")}]
            for cand in candidates:
                if cand.get("config"):
                    picks_by_key.setdefault(
                        config_key(cand["config"]),
                        {"config": cand["config"], "passes": cand.get("passes")},
                    )

        remeasured: dict[str, list[float]] = {k: [] for k in picks_by_key}
        remeasure_ok: dict[str, bool] = {k: True for k in picks_by_key}
        rng = random.Random(self.seed)
        t_re = time.perf_counter()
        if self.remeasure_repeats > 0:
            rem_kwargs = dict(self.measure_kwargs, repeats=1)
            for _ in range(self.remeasure_repeats):
                order = list(picks_by_key)
                rng.shuffle(order)
                for key in order:
                    if not remeasure_ok[key]:
                        continue
                    item = picks_by_key[key]
                    strat = strategy_from_config(
                        strategy_name_for_level(item["config"]["graph_optimization_level"]),
                        item["config"],
                        passes=item.get("passes") or None,
                        check_available=False,
                        allow_default_threads=True,
                        canonicalize=False,
                    )
                    meas = measure_config(self.model_path, strat, **rem_kwargs)
                    if not self._is_eligible(meas):
                        remeasure_ok[key] = False
                        continue
                    remeasured[key].append(float(meas["value_ms"]))
        remeasure_s = time.perf_counter() - t_re

        winner_key = config_key(sweep_winner["config"])
        if self.remeasure_repeats > 0:
            remeasured_med = {
                k: (statistics.median(vals) if vals and remeasure_ok[k] else None)
                for k, vals in remeasured.items()
            }
        else:
            remeasured_med = {winner_key: float(sweep_winner["value_ms"])}
            for entry in methods.values():
                if entry.get("config") and entry.get("search_latency_ms") is not None:
                    remeasured_med.setdefault(config_key(entry["config"]), float(entry["search_latency_ms"]))

        ref_winner = remeasured_med.get(winner_key)
        valid_meds = [v for v in remeasured_med.values() if v is not None]
        best_known = min(valid_meds) if valid_meds else ref_winner
        best_known_key = next((k for k, v in remeasured_med.items() if v == best_known), winner_key)

        for name, entry in methods.items():
            cfg = entry.get("config")
            lat = remeasured_med.get(config_key(cfg)) if cfg else None
            if name == "oracle" and lat is None:
                lat = ref_winner
            entry["latency_ms"] = lat
            entry["regret_vs_sweep_winner"] = regret_or_none(lat, ref_winner)
            entry["regret_vs_best_known"] = regret_or_none(lat, best_known)
            entry["regret"] = entry["regret_vs_best_known"]
            if entry.get("per_seed"):
                seed_regs: list[float] = []
                for ps in entry["per_seed"]:
                    p_lat = remeasured_med.get(config_key(ps["config"])) if ps.get("config") else None
                    ps["latency_ms"] = p_lat
                    ps["regret_vs_best_known"] = regret_or_none(p_lat, best_known)
                    if ps["regret_vs_best_known"] is not None:
                        seed_regs.append(ps["regret_vs_best_known"])
                entry["median_regret_over_seeds"] = statistics.median(seed_regs) if seed_regs else None

        return {
            "kind": "sweep_winner_and_best_known_after_interleaved_remeasure",
            "remeasure_repeats": self.remeasure_repeats,
            "remeasure_time_s": remeasure_s,
            "sweep_winner_config": sweep_winner["config"],
            "sweep_winner_remeasured_ms": ref_winner,
            "best_known_ms": best_known,
            "best_known_config": picks_by_key[best_known_key]["config"] if best_known_key in picks_by_key else None,
        }

    def run(self) -> dict[str, Any]:
        """Execute full comparison suite and return structured report dictionary."""
        sweep_winner, sweep_s, sweep_results = self._run_sweep()
        methods: dict[str, Any] = {
            "oracle": self._method_summary(
                [sweep_winner],
                cost_s=sweep_s,
                evals=len(self.space),
            )
        }

        ort_strat = get_strategy("ort_all")
        ort_meas = measure_config(self.model_path, ort_strat, **self.measure_kwargs)
        methods["ort_default"] = self._method_summary([ort_meas], cost_s=ort_meas["measure_s"], evals=1)

        summary = summarize_graph(load_graph(self.model_path, check=False))
        h_rec = recommend_strategy(summary, client=HeuristicLlmClient(), fallback_on_error=True, dedup=False)
        h_meas = measure_config(self.model_path, h_rec.strategy, **self.measure_kwargs)
        methods["heuristic"] = self._method_summary([h_meas], cost_s=h_meas["measure_s"], evals=1)

        pr_loop = run_llm_loop(
            self.model_path,
            PromptRulesClient(),
            pipeline=self.pipeline,
            rounds=self.llm_rounds,
            use_history=True,
            measure_kwargs=self.measure_kwargs,
        )
        pr_meas = [x["measurement"] for x in pr_loop["rounds"] if x["measurement"] is not None and not x["measurement_reused"]]
        pr_first = pr_meas[:1]
        methods["prompt_rules"] = self._method_summary(
            pr_first,
            cost_s=(pr_first[0]["measure_s"] if pr_first else 0.0) + (pr_loop["rounds"][0]["recommend_ms"] / 1000.0),
            evals=len(pr_first),
        )
        methods["prompt_rules_3shot"] = self._method_summary(
            pr_meas,
            cost_s=pr_loop["wall_time_s"],
            evals=len(pr_meas),
            extra={
                "rounds": self.llm_rounds,
                "unique_configs_measured": pr_loop["unique_configs_measured"],
            },
        )

        methods["random_search"] = self._run_random_search()
        methods["bayesian_opt"] = self._run_bayesian_search()

        if self.llm_client is not None:
            loop = run_llm_loop(
                self.model_path,
                self.llm_client,
                pipeline=self.pipeline,
                rounds=self.llm_rounds,
                use_history=True,
                measure_kwargs=self.measure_kwargs,
            )
            meas_rounds = [
                x["measurement"]
                for x in loop["rounds"]
                if x["measurement"] is not None and not x["measurement_reused"]
            ]
            first = meas_rounds[:1]
            r0 = loop["rounds"][0]
            methods["llm_advisor"] = self._method_summary(
                first,
                cost_s=(first[0]["measure_s"] if first else 0.0) + (r0["recommend_ms"] / 1000.0),
                evals=len(first),
                extra={
                    "fallback_triggered": r0["fallback_triggered"],
                    "rejection_kind": r0["rejection_kind"],
                    "llm_chosen_eval": not r0["fallback_triggered"],
                },
            )
            methods["llm_multi_turn"] = self._method_summary(
                meas_rounds,
                cost_s=loop["wall_time_s"],
                evals=len(meas_rounds),
                extra={
                    "rounds": self.llm_rounds,
                    "llm_calls": loop["llm_calls"],
                    "llm_time_s": loop["llm_time_s"],
                    "gate_rejections": loop["gate_rejections"],
                    "valid_rate": loop["valid_rate"],
                    "fallback_count": sum(1 for x in loop["rounds"] if x["fallback_triggered"]),
                    "llm_chosen_evals": sum(1 for x in loop["rounds"] if not x["fallback_triggered"]),
                    "unique_configs_measured": loop["unique_configs_measured"],
                    "round_log": [
                        {
                            "round": x["round"],
                            "config": x["recommendation"].get("config"),
                            "rationale": x["recommendation"].get("rationale"),
                            "fallback": x["fallback_triggered"],
                            "rejection_kind": x["rejection_kind"],
                            "value_ms": (x["measurement"] or {}).get("value_ms"),
                            "constraint_ok": (x["measurement"] or {}).get("constraint_ok"),
                        }
                        for x in loop["rounds"]
                    ],
                },
            )

        reference = self._remeasure_picks(sweep_winner, methods)
        return {
            "model": str(self.model_path),
            "metric": self.metric,
            "space_size": len(self.space),
            "space_size_raw": self.raw_space_size,
            "canonical": self.canonical,
            "seeds": self.seeds,
            "budget_evals": self.budget_evals,
            "llm_rounds": self.llm_rounds if self.llm_client is not None else None,
            "sweep": {
                "time_s": sweep_s,
                "configs_measured": len(self.space),
                "eligible": sum(1 for r in sweep_results if self._is_eligible(r)),
                "winner_config": sweep_winner["config"],
                "winner_search_latency_ms": sweep_winner["value_ms"],
            },
            "reference": reference,
            "methods": methods,
        }


def run_oracle_and_baselines(
    model_path: Path,
    *,
    budget_evals: int = 12,
    warmup: int = 5,
    iters: int = 20,
    repeats: int = 1,
    metric: str = "p95",
    seed: int = 0,
    seeds: Sequence[int] | None = None,
    include_int8_static: bool = False,
    enforce_constraints: bool = True,
    min_cosine: float = 0.99,
    max_latency_ms: float | None = None,
    llm_client: Any = None,
    llm_rounds: int = 3,
    remeasure_repeats: int = 1,
    canonical: bool = True,
    providers: Sequence[str] | None = None,
    measure_kwargs: dict[str, Any] | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the multi-dimensional space and compare sweep reference vs baselines vs LLM."""
    report = BaselineSuiteRunner(
        model_path,
        budget_evals=budget_evals,
        warmup=warmup,
        iters=iters,
        repeats=repeats,
        metric=metric,
        seed=seed,
        seeds=seeds,
        include_int8_static=include_int8_static,
        enforce_constraints=enforce_constraints,
        min_cosine=min_cosine,
        max_latency_ms=max_latency_ms,
        llm_client=llm_client,
        llm_rounds=llm_rounds,
        remeasure_repeats=remeasure_repeats,
        canonical=canonical,
        providers=providers,
        measure_kwargs=measure_kwargs,
    ).run()
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return report
