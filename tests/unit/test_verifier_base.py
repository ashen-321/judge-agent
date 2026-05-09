"""Unit tests for `judge/verifiers/base.py` — CircuitBreaker semantics and
the `Verifier.run()` degrade-never-fail wrapper."""
from __future__ import annotations

import time

import pytest

from judge.verifiers.base import (
    CircuitBreaker,
    Verifier,
    VerifierConfig,
    clip_log_lr,
)
from schemas.evidence import VerifierResult, VerifierStatus


pytestmark = pytest.mark.unit


class _AlwaysFails(Verifier):
    def _run_impl(self, claim, blackboard, ctx):  # noqa: D401
        raise RuntimeError("intentional failure")


class _AlwaysOk(Verifier):
    def _run_impl(self, claim, blackboard, ctx):  # noqa: D401
        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=VerifierStatus.SUPPORTED,
            log_likelihood_ratio=1.0,
            elapsed_ms=0,
            reliability_prior=self.config.reliability_prior_seed,
        )


class _SlowOk(Verifier):
    def _run_impl(self, claim, blackboard, ctx):  # noqa: D401
        time.sleep(0.02)  # ~20ms
        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=VerifierStatus.SUPPORTED,
            log_likelihood_ratio=0.5,
            elapsed_ms=0,
            reliability_prior=self.config.reliability_prior_seed,
        )


def test_circuit_breaker_opens_on_error_rate(claim_math, bb, ctx):
    v = _AlwaysFails(
        VerifierConfig(
            verifier_id="fail_v",
            verifier_version="t",
            reliability_prior_seed=0.7,
        )
    )
    # min_calls defaults to 8; need >= 8 failures before open.
    for _ in range(10):
        res = v.run(claim_math, bb, ctx)
        assert res.degraded is True
    # Once the breaker is open, further calls short-circuit without running `_run_impl`.
    assert v.config.breaker is not None
    # After enough failures the breaker should be OPEN.
    assert v.config.breaker.state == "open"
    # And further calls are refused with the open-breaker marker.
    refused = v.run(claim_math, bb, ctx)
    assert refused.degraded is True
    assert refused.error == "circuit_breaker_open"


def test_circuit_breaker_cooldown_half_open_then_closed(claim_math, bb, ctx):
    cb = CircuitBreaker(
        verifier_id="fail_v",
        cooldown_s=0.05,  # quick cooldown for the test
        min_calls=4,
        window_size=8,
    )
    v = _AlwaysFails(
        VerifierConfig(
            verifier_id="fail_v",
            verifier_version="t",
            reliability_prior_seed=0.7,
            breaker=cb,
        )
    )
    for _ in range(6):
        v.run(claim_math, bb, ctx)
    assert cb.state == "open"
    time.sleep(0.06)  # wait for cooldown
    # Swap in an always-ok impl and probe; half-open probe should close the breaker.
    ok = _AlwaysOk(
        VerifierConfig(
            verifier_id="fail_v",
            verifier_version="t",
            reliability_prior_seed=0.7,
            breaker=cb,
        )
    )
    res = ok.run(claim_math, bb, ctx)
    assert res.degraded is False
    assert cb.state == "closed"


def test_circuit_breaker_opens_on_latency_p95(claim_math, bb, ctx):
    cb = CircuitBreaker(
        verifier_id="slow",
        latency_p95_ms_threshold=1.0,  # very tight so slow_ok flips it
        min_calls=4,
        window_size=8,
    )
    v = _SlowOk(
        VerifierConfig(
            verifier_id="slow",
            verifier_version="t",
            reliability_prior_seed=0.7,
            breaker=cb,
        )
    )
    for _ in range(6):
        v.run(claim_math, bb, ctx)
    assert cb.state == "open"


def test_clip_log_lr_clamps_and_coerces_nan():
    import math

    assert clip_log_lr(0.0) == 0.0
    assert clip_log_lr(100.0) == pytest.approx(math.log(20.0))
    assert clip_log_lr(-100.0) == pytest.approx(-math.log(20.0))
    assert clip_log_lr(float("nan")) == 0.0
    assert clip_log_lr(float("inf")) == 0.0
    assert clip_log_lr(float("-inf")) == 0.0


def test_run_never_raises_on_impl_exception(claim_math, bb, ctx):
    v = _AlwaysFails(
        VerifierConfig(
            verifier_id="bogus",
            verifier_version="t",
            reliability_prior_seed=0.7,
        )
    )
    res = v.run(claim_math, bb, ctx)
    assert res.degraded is True
    assert res.status == VerifierStatus.UNVERIFIABLE
    assert res.error is not None
    assert "RuntimeError" in res.error


def test_run_clips_log_lr_from_impl(claim_math, bb, ctx):
    import math

    class _OverCap(Verifier):
        def _run_impl(self, claim, blackboard, ctx):
            return VerifierResult(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                status=VerifierStatus.SUPPORTED,
                log_likelihood_ratio=99.0,  # far above cap
                elapsed_ms=0,
                reliability_prior=self.config.reliability_prior_seed,
            )

    v = _OverCap(
        VerifierConfig(verifier_id="over", verifier_version="t", reliability_prior_seed=0.7)
    )
    res = v.run(claim_math, bb, ctx)
    assert res.log_likelihood_ratio == pytest.approx(math.log(20.0))
