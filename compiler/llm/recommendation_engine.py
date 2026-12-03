"""Turn a graph summary into an allowlisted Strategy (LLM cannot escape the set)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from compiler.graph.graph_summary import GraphSummary
from compiler.llm.llm_client import (
    LlmProposal,
    build_client,
    canonical_config_key,
    history_canonical_keys,
)
from compiler.llm.prompts import PromptBudgetError
from compiler.llm.transport import TransportError
from compiler.schema_validate import SchemaError
from compiler.strategies import (
    ALLOWED_STRATEGY_NAMES,
    Strategy,
    get_strategy,
    strategy_from_config,
)


class DuplicateProposalError(SchemaError):
    """Raised when the advisor repeats a configuration already explored."""


def _classify_rejection(exc: Exception) -> str:
    if isinstance(exc, TransportError):
        return "transport"
    if isinstance(exc, PromptBudgetError):
        return "budget"
    if isinstance(exc, DuplicateProposalError):
        return "duplicate"
    return "validity"


@dataclass(frozen=True, slots=True)
class Recommendation:
    strategy: Strategy
    rationale: str
    source: str
    proposal: LlmProposal
    fallback_triggered: bool = False
    rejection_reason: str | None = None
    rejection_kind: str | None = None
    llm_calls: int = 0
    duplicate_retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "strategy": self.strategy.name,
            "config": self.strategy.config_dict(),
            "canonicalized": list(self.strategy.canonicalized),
            "passes": list(self.strategy.passes),
            "rationale": self.rationale,
            "source": self.source,
            "fallback_triggered": self.fallback_triggered,
        }
        if self.rejection_reason is not None:
            out["rejection_reason"] = self.rejection_reason
        if self.rejection_kind is not None:
            out["rejection_kind"] = self.rejection_kind
        if self.llm_calls:
            out["llm_calls"] = self.llm_calls
        if self.duplicate_retries:
            out["duplicate_retries"] = self.duplicate_retries
        return out


def load_recent_history(results_dir: Path | None, *, model_sha256: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
    if results_dir is None:
        return []
    history_path = results_dir / "history.jsonl"
    if not history_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if model_sha256 and rec.get("model", {}).get("sha256") != model_sha256:
            continue
        records.append(rec)
    return records[-limit:]


def recommend_strategy(
    summary: GraphSummary,
    *,
    client: Any = None,
    override: str | None = None,
    override_strategy: Strategy | None = None,
    history_feedback: list[dict[str, Any]] | None = None,
    exclude_configs: Sequence[dict[str, Any]] | None = None,
    dedup: bool = True,
    fallback_on_error: bool = False,
    max_dedup_retries: int = 1,
) -> Recommendation:
    """Recommend and validate an allowlisted Strategy, rejecting repeated history or excluded configs."""
    if override_strategy is not None:
        proposal = LlmProposal(
            strategy=override_strategy.name,
            config=override_strategy.config_dict(),
            passes=override_strategy.passes,
            rationale="caller strategy override",
            source="override",
        )
        return Recommendation(
            strategy=override_strategy,
            rationale=proposal.rationale,
            source=proposal.source,
            proposal=proposal,
        )

    if override is not None:
        strategy = get_strategy(override)
        proposal = LlmProposal(
            strategy=override,
            passes=strategy.passes,
            rationale="caller override",
            source="override",
        )
        return Recommendation(strategy=strategy, rationale=proposal.rationale, source=proposal.source, proposal=proposal)

    active = client or build_client()
    llm_calls = 0
    duplicate_retries = 0
    try:
        seen_keys = set(history_canonical_keys(history_feedback, model_sha256=summary.sha256)) if dedup else set()
        if dedup and exclude_configs:
            for cfg in exclude_configs:
                if isinstance(cfg, dict):
                    seen_keys.add(canonical_config_key(cfg))

        feedback_for_call = list(history_feedback) if history_feedback is not None else None
        retries = max(0, int(max_dedup_retries)) if dedup else 0
        strategy: Strategy | None = None
        proposal: LlmProposal | None = None

        for dedup_attempt in range(retries + 1):
            llm_calls += 1
            proposal = active.propose(summary, history_feedback=feedback_for_call)
            if proposal.config is not None:
                strategy = strategy_from_config(
                    proposal.strategy,
                    proposal.config,
                    passes=proposal.passes,
                )
            else:
                base = get_strategy(proposal.strategy)
                if proposal.passes is not None:
                    strategy = strategy_from_config(
                        base.name,
                        base.config_dict(),
                        passes=proposal.passes,
                        allow_default_threads=True,
                    )
                else:
                    strategy = base
            if strategy.name not in ALLOWED_STRATEGY_NAMES:
                strategy = get_strategy("baseline")

            if not seen_keys:
                break
            cand_key = canonical_config_key(strategy.config_dict(), strategy_name=strategy.name)
            if cand_key not in seen_keys:
                if dedup_attempt > 0:
                    proposal = LlmProposal(
                        strategy=proposal.strategy,
                        rationale=proposal.rationale,
                        source=proposal.source,
                        config=proposal.config,
                        passes=proposal.passes,
                        raw_reply=proposal.raw_reply,
                        decision_ms=proposal.decision_ms,
                        attempts=proposal.attempts + dedup_attempt,
                        first_try_valid=False,
                        response_model=proposal.response_model,
                        prompt_text=proposal.prompt_text,
                        prompt_chars=proposal.prompt_chars,
                        prompt_budget_satisfied=proposal.prompt_budget_satisfied,
                    )
                break
            if dedup_attempt >= retries:
                raise DuplicateProposalError(
                    f"Duplicate configuration already tested in history_feedback: {cand_key}"
                )
            duplicate_retries += 1
            if feedback_for_call is not None:
                feedback_for_call.append(
                    {
                        "model": {"sha256": summary.sha256},
                        "strategy": {"strategy": strategy.name, "config": strategy.config_dict()},
                        "compile": {"ok": False},
                        "constraints": {
                            "enforced": True,
                            "ok": False,
                            "violations": ["duplicate_config_rejected"],
                        },
                        "constraint_ok": False,
                    }
                )

        assert strategy is not None and proposal is not None
        return Recommendation(
            strategy=strategy,
            rationale=proposal.rationale,
            source=proposal.source,
            proposal=proposal,
            llm_calls=llm_calls,
            duplicate_retries=duplicate_retries,
        )
    except Exception as exc:
        if not fallback_on_error:
            raise
        safe = get_strategy("baseline")
        fallback_proposal = LlmProposal(
            strategy=safe.name,
            config=safe.config_dict(),
            passes=safe.passes,
            rationale=f"Deterministic fallback to baseline after gate rejection: {exc}",
            source=f"fallback({getattr(active, 'name', 'unknown')})",
            first_try_valid=False,
        )
        return Recommendation(
            strategy=safe,
            rationale=fallback_proposal.rationale,
            source=fallback_proposal.source,
            proposal=fallback_proposal,
            fallback_triggered=True,
            rejection_reason=f"{type(exc).__name__}: {exc}",
            rejection_kind=_classify_rejection(exc),
            llm_calls=llm_calls,
            duplicate_retries=duplicate_retries,
        )
