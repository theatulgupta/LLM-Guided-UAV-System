"""LLM advisor interfaces, prompt builders, and recommendation engine."""

from __future__ import annotations

from compiler.llm.llm_client import (
    DEFAULT_ADVISOR_REGISTRY,
    Advisor,
    AdvisorRegistry,
    HeuristicLlmClient,
    LlmProposal,
    MockLlmClient,
    OpenAIChatAdvisor,
    PromptRulesClient,
    build_client,
)
from compiler.llm.recommendation_engine import Recommendation, recommend_strategy
from compiler.llm.transport import (
    DEFAULT_PROVIDER_REGISTRY,
    OpenAICompatibleTransport,
    ProviderRegistry,
    resolve_provider_config,
)

__all__ = [
    "Advisor",
    "AdvisorRegistry",
    "DEFAULT_ADVISOR_REGISTRY",
    "DEFAULT_PROVIDER_REGISTRY",
    "HeuristicLlmClient",
    "LlmProposal",
    "MockLlmClient",
    "OpenAIChatAdvisor",
    "OpenAICompatibleTransport",
    "PromptRulesClient",
    "ProviderRegistry",
    "Recommendation",
    "build_client",
    "recommend_strategy",
    "resolve_provider_config",
]
