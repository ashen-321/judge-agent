"""LLM provider abstractions. All concrete providers behave identically through the ABC.

Every provider call in the codebase flows through `response_cache.CachedProvider`
and `cost_ledger.CostLedger`. Bypassing either is a bug.
"""
from judge.providers.base import (
    Capability,
    Completion,
    HealthStatus,
    LLMProvider,
    Message,
    ProviderError,
    RateLimitError,
)

__all__ = [
    "Capability",
    "Completion",
    "HealthStatus",
    "LLMProvider",
    "Message",
    "ProviderError",
    "RateLimitError",
]
