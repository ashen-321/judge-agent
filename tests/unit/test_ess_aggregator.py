"""§2.4 aggregator unit tests — ESS scaling + τ·tanh soft-cap.

The design doc explicitly warns against the naive sum `Σ log LR_i` because
production channels violate conditional independence. These tests verify
the corrected aggregator doesn't saturate the sigmoid and that N_eff
shrinks with correlated channels.
"""
from __future__ import annotations

import math

from judge.wiring_anthropic import (
    _aggregate_channel,
    _CLASS_RHO,
    _LOG20,
    _n_eff_structural,
    _rho,
    _verifier_class,
)


def test_verifier_class_mapping() -> None:
    assert _verifier_class("logical-0") == "llm"
    assert _verifier_class("logical-17") == "llm"
    assert _verifier_class("math_cas") == "cas"
    assert _verifier_class("debate") == "debate"
    assert _verifier_class("retrieval-wiki") == "retrieval"
    assert _verifier_class("unknown") == "other"


def test_rho_same_class_high() -> None:
    assert _rho("llm", "llm") == _CLASS_RHO[("llm", "llm")]
    # Cross-class much lower than within-class.
    assert _rho("llm", "cas") < _rho("llm", "llm")


def test_n_eff_independent_channels_gives_k() -> None:
    # Two heterogeneous channel classes → should approach k (full independence).
    n_eff = _n_eff_structural(["math_cas", "retrieval-wiki"])
    assert n_eff > 1.5, f"expected high N_eff, got {n_eff}"


def test_n_eff_homogeneous_llms_shrinks() -> None:
    # Three LLM jurors with ρ=0.7 → N_eff ≈ 9 / (3 + 6*0.7) = 9/7.2 ≈ 1.25.
    n_eff = _n_eff_structural(["logical-0", "logical-1", "logical-2"])
    assert 1.1 < n_eff < 1.5, f"expected ~1.25, got {n_eff}"


def test_n_eff_single_channel_is_one() -> None:
    assert _n_eff_structural(["logical-0"]) == 1.0


def test_aggregator_prevents_saturation() -> None:
    """184 strongly-correlated log-LRs at ±log(20) should NOT saturate.

    The previous naive aggregator produced sigmoid(-24) ≈ 1e-11. The
    corrected aggregator with ρ=0.7 LLM correlation should bound the
    logit at τ = log(20)·√N_eff ≈ log(20)·√1.25 ≈ 3.35.
    """
    log_lrs = [-math.log(20.0)] * 180 + [math.log(20.0)] * 4  # heavily refuted
    verifier_ids = [f"logical-{i % 3}" for i in range(len(log_lrs))]
    capped, n_eff = _aggregate_channel(log_lrs, verifier_ids)
    # τ bound. With homogeneous LLM channels N_eff≈1.3, τ≈log(20)·√1.3 ≈ 3.41.
    tau = _LOG20 * math.sqrt(max(n_eff, 1.0))
    assert abs(capped) <= tau + 1e-6
    # Score from capped logit mustn't be 1e-11 pathological.
    score = 1.0 / (1.0 + math.exp(-capped))
    assert score > 1e-3, f"score should not be pathologically small, got {score}"
    assert score < 0.5, "refuted-dominant evidence should still pull below 0.5"


def test_aggregator_heterogeneous_has_more_signal() -> None:
    """Same log-LRs across heterogeneous channels should have larger |capped|
    than across purely-LLM channels, because N_eff is larger → τ is larger →
    the soft-cap clamps less aggressively."""
    log_lrs = [-math.log(20.0)] * 6
    homogeneous_ids = ["logical-0"] * 6
    heterogeneous_ids = [
        "logical-0",
        "math_cas",
        "retrieval-wiki",
        "sandbox",
        "debate",
        "logical-1",
    ]
    capped_h, n_eff_h = _aggregate_channel(log_lrs, homogeneous_ids)
    capped_t, n_eff_t = _aggregate_channel(log_lrs, heterogeneous_ids)
    assert n_eff_t > n_eff_h
    assert abs(capped_t) >= abs(capped_h)


def test_aggregator_empty_returns_zero() -> None:
    capped, n_eff = _aggregate_channel([], [])
    assert capped == 0.0
    assert n_eff == 0.0


def test_aggregator_balanced_evidence_near_zero() -> None:
    """Equal supported/refuted evidence should land near zero logit."""
    log_lrs = [math.log(20.0), -math.log(20.0)]
    verifier_ids = ["logical-0", "logical-1"]
    capped, _ = _aggregate_channel(log_lrs, verifier_ids)
    assert abs(capped) < 0.01
