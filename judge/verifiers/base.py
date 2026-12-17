"""Verifier ABC, exceptions, and circuit-breaker helper.

Every verifier in the panel implements `Verifier.run(claim, blackboard, ctx)`
returning a `VerifierResult` (schemas/evidence.py). The contract:

  * No verifier call may raise out of `run()`. Internal failures are converted
    to a `degraded=True` `VerifierResult` with `status=UNVERIFIABLE` and a
    finite `log_likelihood_ratio=0.0`. This implements the "circuit
    breakers degrade, never fail" guarantee.
  * Verifiers MUST respect `ctx.budget` (wall-clock + tokens) and surrender
    early with a degraded result when exhausted.
  * Verifiers MUST NOT open network sockets unless `ctx.policy` explicitly
    allows it. Retrieval / formal / sandbox verifiers override this with
    their own stricter checks (fail-closed on mismatch).
  * The `log_likelihood_ratio` written by any verifier is pre-softcap:
    |log_LR| ≤ log(20) ≈ 2.996. The aggregator applies the channel-count-
    aware soft-cap (correlation-aware ESS aggregator) on top of this.

Circuit breaker semantics:
  * Per-verifier rolling window of recent calls (success / error / latency).
  * Flips OPEN when error-rate exceeds threshold OR p95 latency > budget.
  * OPEN state converts every further call into a degraded result with
    `error="circuit_breaker_open"` — matches the degrade-never-fail
    policy. The breaker HALF_OPEN state admits a single probe after the
    cooldown window; success closes the breaker.

This module is designed to be safely importable without any LLM provider,
SymPy, Z3, or sandbox runtime — those are lazily imported in concrete
verifier modules so that a test environment with missing deps can still
import the ABC and the breaker.
"""
from __future__ import annotations

import abc
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from schemas.evidence import VerifierResult, VerifierStatus

if TYPE_CHECKING:
    from schemas.claim import Claim

log = logging.getLogger(__name__)

# Pre-softcap bound per-verifier; aggregator will further soft-cap.
LOG_LR_CAP: float = math.log(20.0)


class VerifierError(RuntimeError):
    """Base exception for verifier-internal failures. Must not escape `run()`."""


class CircuitBreakerOpen(VerifierError):
    """Raised inside `Verifier.run()` when the breaker refuses a call. Caught
    internally and converted into a degraded `VerifierResult`."""


class _BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """Per-verifier error-rate + latency circuit breaker.

    Attributes:
        verifier_id: Identifier for logging / metrics.
        error_rate_threshold: Flip to OPEN when rolling error fraction exceeds this.
        latency_p95_ms_threshold: Flip to OPEN when rolling p95 latency exceeds this.
        window_size: Size of the rolling call window.
        min_calls: Minimum calls before the breaker may flip (prevents first-call
            flapping).
        cooldown_s: Seconds the breaker stays OPEN before moving to HALF_OPEN.
    """

    verifier_id: str
    error_rate_threshold: float = 0.5
    latency_p95_ms_threshold: float = 60_000.0
    window_size: int = 32
    min_calls: int = 8
    cooldown_s: float = 30.0

    _calls: deque = field(default_factory=deque)  # (ok: bool, latency_ms: float)
    _state: _BreakerState = _BreakerState.CLOSED
    _opened_at: float | None = None

    def allow(self) -> bool:
        """Consult before issuing a call. Updates HALF_OPEN transitions."""
        if self._state is _BreakerState.OPEN:
            assert self._opened_at is not None
            if time.monotonic() - self._opened_at >= self.cooldown_s:
                self._state = _BreakerState.HALF_OPEN
                return True
            return False
        return True

    def record(self, *, ok: bool, latency_ms: float) -> None:
        """Record a call outcome. May flip breaker state."""
        self._calls.append((ok, latency_ms))
        while len(self._calls) > self.window_size:
            self._calls.popleft()

        # HALF_OPEN probe outcome decides the next state.
        if self._state is _BreakerState.HALF_OPEN:
            if ok:
                self._state = _BreakerState.CLOSED
                self._opened_at = None
                log.info("circuit_breaker_closed", extra={"verifier": self.verifier_id})
            else:
                self._state = _BreakerState.OPEN
                self._opened_at = time.monotonic()
                log.warning("circuit_breaker_reopen", extra={"verifier": self.verifier_id})
            return

        if len(self._calls) < self.min_calls:
            return
        if self._error_rate() > self.error_rate_threshold or self._p95() > self.latency_p95_ms_threshold:
            self._state = _BreakerState.OPEN
            self._opened_at = time.monotonic()
            log.warning(
                "circuit_breaker_open",
                extra={
                    "verifier": self.verifier_id,
                    "error_rate": self._error_rate(),
                    "p95_ms": self._p95(),
                },
            )

    @property
    def state(self) -> str:
        return self._state.value

    def _error_rate(self) -> float:
        if not self._calls:
            return 0.0
        errs = sum(1 for ok, _ in self._calls if not ok)
        return errs / len(self._calls)

    def _p95(self) -> float:
        if not self._calls:
            return 0.0
        xs = sorted(lat for _, lat in self._calls)
        idx = max(0, int(math.ceil(0.95 * len(xs)) - 1))
        return xs[idx]


class Context(Protocol):
    """Runtime context expected from cluster A. Duck-typed to avoid circular imports."""

    budget: Any
    policy: Any
    trace_id: str
    retrieval_snapshot_id: str | None


class Blackboard(Protocol):
    """Shared blackboard from cluster A. Duck-typed."""

    def evidence(self, claim_id: str) -> list[VerifierResult]:
        ...

    def dissent(self, claim_id: str, note: str) -> None:
        ...

    def disputed_claims(self) -> list[Any]:  # list[Claim]
        ...


@dataclass
class VerifierConfig:
    """Per-verifier declarative config. Seed values; learned values come from
    the calibration artifact and override these at startup."""

    verifier_id: str
    verifier_version: str
    reliability_prior_seed: float = 0.70
    timeout_s: float = 30.0
    breaker: CircuitBreaker | None = None


def clip_log_lr(x: float) -> float:
    """Clip a log-LR into the per-verifier pre-softcap bound |·| ≤ log(20).
    NaN/inf are coerced to 0.0 (the aggregator penalizes unverifiable anyway)."""
    if not math.isfinite(x):
        return 0.0
    if x > LOG_LR_CAP:
        return LOG_LR_CAP
    if x < -LOG_LR_CAP:
        return -LOG_LR_CAP
    return x


def degraded_result(
    *,
    verifier_id: str,
    verifier_version: str,
    claim_id: str,
    reliability_prior: float,
    elapsed_ms: int,
    error: str,
    cost_tokens: int = 0,
    cost_usd: float = 0.0,
) -> VerifierResult:
    """Build a `degraded=True` result used when a verifier fails softly."""
    return VerifierResult(
        verifier_id=verifier_id,
        verifier_version=verifier_version,
        claim_id=claim_id,
        status=VerifierStatus.UNVERIFIABLE,
        log_likelihood_ratio=0.0,
        evidence_refs=[],
        elapsed_ms=elapsed_ms,
        cost_tokens=cost_tokens,
        cost_usd=cost_usd,
        reliability_prior=reliability_prior,
        degraded=True,
        error=error,
    )


class Verifier(abc.ABC):
    """Abstract base class for all verifiers in the panel.

    Concrete verifiers inherit from this and implement `_run_impl`, NOT `run`.
    The base `run()` wraps `_run_impl` with:
        * circuit-breaker admission
        * latency timing
        * top-level exception trap → degraded result
        * log-LR clipping
    """

    config: VerifierConfig

    def __init__(self, config: VerifierConfig) -> None:
        self.config = config
        if self.config.breaker is None:
            self.config.breaker = CircuitBreaker(verifier_id=config.verifier_id)

    @property
    def verifier_id(self) -> str:
        return self.config.verifier_id

    @property
    def verifier_version(self) -> str:
        return self.config.verifier_version

    @abc.abstractmethod
    def _run_impl(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        """Concrete verification. May raise; base wrapper converts to degraded."""

    def run(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        """Wrap `_run_impl` with breaker, timing, and soft-fail semantics."""
        breaker = self.config.breaker
        assert breaker is not None  # set in __init__
        t0 = time.monotonic()

        if not breaker.allow():
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=elapsed_ms,
                error="circuit_breaker_open",
            )

        try:
            result = self._run_impl(claim, blackboard, ctx)
        except CircuitBreakerOpen as e:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            breaker.record(ok=False, latency_ms=float(elapsed_ms))
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=elapsed_ms,
                error=f"circuit_breaker_open:{e}",
            )
        except Exception as e:  # noqa: BLE001 — degrade-never-fail is a hard invariant
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            breaker.record(ok=False, latency_ms=float(elapsed_ms))
            log.exception(
                "verifier_exception", extra={"verifier": self.verifier_id, "claim": claim.claim_id}
            )
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=elapsed_ms,
                error=f"{type(e).__name__}:{e}",
            )

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        # Clip log-LR and stamp elapsed time if the impl didn't.
        clipped = clip_log_lr(result.log_likelihood_ratio)
        if clipped != result.log_likelihood_ratio or result.elapsed_ms <= 0:
            result = result.model_copy(
                update={"log_likelihood_ratio": clipped, "elapsed_ms": max(result.elapsed_ms, elapsed_ms)}
            )
        ok = not result.degraded and result.status is not VerifierStatus.UNVERIFIABLE
        breaker.record(ok=ok, latency_ms=float(result.elapsed_ms))
        return result
