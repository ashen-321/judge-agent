"""LLMProvider ABC (deploy §PROVIDERS).

All concrete providers (Bedrock Runtime, Bedrock Mantle, Gemini,
OpenAI-compatible) implement THIS contract. Router and verifier code
reference providers only through the ABC — never by vendor class.

All provider calls flow through providers/response_cache.py (KMS-encrypted,
tenant-scoped) and providers/cost_ledger.py. A verifier that bypasses
either is a bug.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

Capability = Literal["json_mode", "tools", "logprobs", "long_context"]


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None


@dataclass
class Completion:
    """Unified completion record. Round-trip serializable for the response cache."""

    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    finish_reason: Literal["stop", "length", "tool_use", "error"]
    model_id: str
    provider_id: str
    latency_ms: int
    request_hash: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    logprobs: dict[str, float] | None = None
    raw_response: dict[str, Any] = field(default_factory=dict)
    # v5: cache discipline. An uncached call must set cache_hit=False; the
    # response_cache wrapper flips this when serving from cache.
    cache_hit: bool = False
    cache_ref: str | None = None
    # v5: propagates to verdict.provenance.provider_response_cache_ref.
    generated_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class HealthStatus:
    ok: bool
    provider_id: str
    model_id: str
    rate_limit_remaining_rpm: int | None = None
    rate_limit_remaining_tpm: int | None = None
    drift_distance: float | None = None
    last_checked: datetime = field(default_factory=datetime.utcnow)
    error: str | None = None


class ProviderError(RuntimeError):
    """Base for provider-layer exceptions."""


class RateLimitError(ProviderError):
    """429-class; router should rotate to next fallback."""


class LLMProvider(abc.ABC):
    """Unified LLM provider contract.

    Implementations must:
      1. Route every call through response_cache.py and cost_ledger.py.
      2. Surface logprobs when `supports("logprobs")`.
      3. Honor per-model RPM/TPM limits documented in providers.yaml.
      4. Never hard-code a model id; accept the registered provider-model pair.
    """

    provider_id: str
    model_id: str

    @abc.abstractmethod
    def complete(
        self,
        messages: list[Message],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 4096,
        tool_registry: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Completion:
        """Run a single completion. MUST go through response-cache/cost-ledger."""

    @abc.abstractmethod
    def get_logprobs(self, messages: list[Message], candidate: str) -> float | None:
        """Return log P(candidate | messages). None iff provider does not expose logprobs."""

    @abc.abstractmethod
    def health_check(self) -> HealthStatus:
        """Cheap check, including a drift-probe read-only call when supported."""

    @abc.abstractmethod
    def supports(self, capability: Capability) -> bool:
        """Capability advertisement. Consulted by the router."""
