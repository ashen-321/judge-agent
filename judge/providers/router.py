"""Capability-class → (provider_id → fallback chain) routing.

The router is the ONLY place that knows which concrete provider handles a
given logical role. Verifier and jury code request a capability class; the
router returns a provider instance. On failure (rate-limit / 5xx / timeout /
circuit-break / quarantine), the router rotates to the next entry in the
chain.

Never hard-code a model id outside this module.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog
import yaml

from judge.providers.base import (
    Completion,
    LLMProvider,
    ProviderError,
    RateLimitError,
)

logger = structlog.get_logger(__name__)


CAPABILITY_CLASSES = (
    "strong_reasoning",
    "fast_cheap",
    "schema_extraction",
    "debate_adversary_a",
    "debate_adversary_b",
    "long_context",
)


@dataclass
class _CircuitState:
    """Per-provider circuit-breaker state."""

    provider_id: str
    consecutive_failures: int = 0
    open_until: float = 0.0
    quarantined: bool = False           # drift-check sets this


class RouterError(RuntimeError):
    """All fallback entries exhausted."""


@dataclass
class Router:
    """Dispatch by capability class with fallback chain + circuit breakers."""

    routing_table: dict[str, list[str]]
    providers: dict[str, LLMProvider]
    breaker_threshold: int = 3
    breaker_cooldown_s: float = 30.0
    circuits: dict[str, _CircuitState] = field(default_factory=dict)

    # ---------------------------------------------------------------- factory

    @classmethod
    def from_config(
        cls,
        providers_yaml_path: str | Path,
        *,
        providers: dict[str, LLMProvider],
    ) -> Router:
        path = Path(providers_yaml_path)
        with path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        routing = cfg.get("routing", {}) or {}
        routing_table: dict[str, list[str]] = {}
        for cls_name in CAPABILITY_CLASSES:
            entries = routing.get(cls_name)
            if not entries:
                logger.warning("router.missing_class", cls_name=cls_name)
                routing_table[cls_name] = []
                continue
            routing_table[cls_name] = list(entries)
        # Flag any extra classes the operator defined (strict allowlist).
        for cls_name in routing:
            if cls_name not in CAPABILITY_CLASSES:
                logger.warning("router.unknown_class", cls_name=cls_name)
        return cls(routing_table=routing_table, providers=providers)

    # ---------------------------------------------------------------- admin

    def quarantine(self, provider_id: str, *, reason: str = "drift") -> None:
        state = self._circuit(provider_id)
        state.quarantined = True
        logger.warning("router.quarantine", provider_id=provider_id, reason=reason)

    def unquarantine(self, provider_id: str) -> None:
        state = self._circuit(provider_id)
        state.quarantined = False
        state.consecutive_failures = 0
        state.open_until = 0.0
        logger.info("router.unquarantine", provider_id=provider_id)

    def is_quarantined(self, provider_id: str) -> bool:
        return self._circuit(provider_id).quarantined

    # ---------------------------------------------------------------- route

    def route(self, capability_class: str) -> list[LLMProvider]:
        """Return the ordered list of live providers for a capability class."""
        if capability_class not in self.routing_table:
            raise RouterError(f"unknown capability class: {capability_class}")
        chain = self.routing_table[capability_class]
        out: list[LLMProvider] = []
        now = time.time()
        for pid in chain:
            provider = self.providers.get(pid)
            if provider is None:
                logger.warning("router.provider_missing", provider_id=pid)
                continue
            state = self._circuit(pid)
            if state.quarantined:
                continue
            if state.open_until > now:
                continue
            out.append(provider)
        return out

    def call(
        self,
        capability_class: str,
        *,
        complete_kwargs: dict[str, Any],
    ) -> Completion:
        """Try each live provider in order; rotate on rate-limit / ProviderError.

        Caller passes the same kwargs they'd send to LLMProvider.complete(),
        minus the provider reference itself.
        """
        live = self.route(capability_class)
        if not live:
            raise RouterError(
                f"no live providers available for {capability_class}; "
                "all quarantined, broken-open, or missing."
            )
        last_exc: Exception | None = None
        for provider in live:
            try:
                completion = provider.complete(**complete_kwargs)
            except RateLimitError as e:
                self._record_failure(provider.provider_id)
                last_exc = e
                logger.warning(
                    "router.rate_limit",
                    provider_id=provider.provider_id,
                    error=str(e),
                )
                continue
            except ProviderError as e:
                self._record_failure(provider.provider_id)
                last_exc = e
                logger.warning(
                    "router.provider_error",
                    provider_id=provider.provider_id,
                    error=str(e),
                )
                continue
            else:
                self._record_success(provider.provider_id)
                return completion
        raise RouterError(
            f"all {len(live)} providers for {capability_class} failed: {last_exc}"
        )

    # ---------------------------------------------------------------- internals

    def _circuit(self, provider_id: str) -> _CircuitState:
        state = self.circuits.get(provider_id)
        if state is None:
            state = _CircuitState(provider_id=provider_id)
            self.circuits[provider_id] = state
        return state

    def _record_failure(self, provider_id: str) -> None:
        state = self._circuit(provider_id)
        state.consecutive_failures += 1
        if state.consecutive_failures >= self.breaker_threshold:
            state.open_until = time.time() + self.breaker_cooldown_s
            logger.warning(
                "router.breaker_open",
                provider_id=provider_id,
                failures=state.consecutive_failures,
                cooldown_s=self.breaker_cooldown_s,
            )

    def _record_success(self, provider_id: str) -> None:
        state = self._circuit(provider_id)
        state.consecutive_failures = 0
        state.open_until = 0.0
