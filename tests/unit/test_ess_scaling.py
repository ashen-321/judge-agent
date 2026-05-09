"""ESS-scaling unit tests (§2.4).

Invariants verified:
- Identity Sigma recovers the naive sum.
- Fully-correlated Sigma collapses to one effective channel.
- Softcap is monotone in the pre-cap sum.
- Softcap bounds the magnitude by tau = log(cap_factor) * sqrt(N_eff).
- Pearson-correlation estimator on samples is well-formed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from judge.aggregator.ess_scaling import (
    EssParams,
    aggregate_logits,
    pearson_correlation_from_samples,
)


@pytest.mark.unit
def test_identity_sigma_recovers_naive_sum() -> None:
    k = 5
    sigma = np.eye(k)
    log_lrs = np.array([0.2, -0.3, 0.5, -0.1, 0.4])
    res = aggregate_logits(log_lrs, prior_correct=0.5, params=EssParams(sigma=sigma, softcap=False))
    # N_eff = k -> scaling factor (N_eff/k) = 1 -> raw sum.
    assert res["n_eff"] == pytest.approx(k, rel=1e-9)
    # posterior logit = sum = 0.7
    expected_post = 1.0 / (1.0 + math.exp(-0.7))
    assert res["posterior"] == pytest.approx(expected_post, rel=1e-9)
    assert res["log_lr_joint"] == pytest.approx(0.7, rel=1e-9)


@pytest.mark.unit
def test_fully_correlated_sigma_collapses_to_single_channel() -> None:
    k = 4
    sigma = np.ones((k, k))  # unit diagonal is already 1
    log_lrs = np.array([0.5, 0.5, 0.5, 0.5])
    res = aggregate_logits(log_lrs, prior_correct=0.5, params=EssParams(sigma=sigma, softcap=False))
    # N_eff = 1; (N_eff/k) * sum = 0.5
    assert res["n_eff"] == pytest.approx(1.0, rel=1e-9)
    assert res["log_lr_joint"] == pytest.approx(0.5, rel=1e-9)


@pytest.mark.unit
def test_softcap_monotone_and_bounded() -> None:
    # Strictly monotone: doubling the raw sum does not decrease the capped value.
    sigma = np.eye(3)
    cap = math.log(20.0)
    prior = 0.5
    prev = -math.inf
    for s in np.linspace(0.0, 30.0, 40):
        lrs = np.full(3, s / 3.0)
        res = aggregate_logits(lrs, prior, EssParams(sigma=sigma, cap_log_factor=cap))
        assert res["log_lr_joint"] >= prev - 1e-12
        prev = res["log_lr_joint"]
        # bounded by tau = cap * sqrt(N_eff) = cap * sqrt(3)
        bound = cap * math.sqrt(3.0)
        assert abs(res["log_lr_joint"]) <= bound + 1e-9


@pytest.mark.unit
def test_empty_evidence_returns_prior() -> None:
    res = aggregate_logits(np.array([]), prior_correct=0.3)
    assert res["posterior"] == pytest.approx(0.3)
    assert res["log_lr_joint"] == 0.0
    assert res["n_eff"] == 0.0
    assert res["regime_posteriors"] is None


@pytest.mark.unit
def test_bad_sigma_diagonal_rejected() -> None:
    sigma = np.array([[0.9, 0.2], [0.2, 1.0]])
    with pytest.raises(ValueError):
        aggregate_logits(
            np.array([0.1, 0.1]),
            prior_correct=0.5,
            params=EssParams(sigma=sigma),
        )


@pytest.mark.unit
def test_pearson_correlation_matrix_has_unit_diagonal_and_valid_range() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 4))
    # inject correlation
    x[:, 1] = 0.8 * x[:, 0] + 0.2 * x[:, 1]
    sigma = pearson_correlation_from_samples(x)
    assert sigma.shape == (4, 4)
    assert np.allclose(np.diag(sigma), 1.0, atol=1e-6)
    assert np.all(sigma >= -1.0) and np.all(sigma <= 1.0)
    # the induced correlation should be positive.
    assert sigma[0, 1] > 0.5
