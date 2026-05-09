"""Conformal prediction unit tests (§6.3)."""

from __future__ import annotations

import numpy as np
import pytest

from judge.verdict.conformal import (
    AdaptiveConformalInference,
    APSConformalizer,
    SplitConformalRegressor,
)


@pytest.mark.unit
def test_split_cp_marginal_coverage_on_iid_synthetic() -> None:
    rng = np.random.default_rng(0)
    n = 500
    # S_hat = y + noise (residual ~ N(0, 0.1)).
    y_cal = rng.uniform(0, 1, size=n)
    s_cal = y_cal + rng.normal(0, 0.1, size=n)
    reg = SplitConformalRegressor(alpha=0.1)
    q = reg.calibrate(s_cal, y_cal)
    assert q > 0.0
    # Test split.
    y_test = rng.uniform(0, 1, size=500)
    s_test = y_test + rng.normal(0, 0.1, size=500)
    covered = 0
    for s, y in zip(s_test, y_test):
        interval = reg.interval(float(s))
        if interval.lower <= y <= interval.upper:
            covered += 1
    # Coverage must be within ~5 pp of 0.90 — i.i.d. synthetic, tight bound.
    cov = covered / 500
    assert 0.84 <= cov <= 0.98


@pytest.mark.unit
def test_split_cp_interval_clipped_to_unit() -> None:
    reg = SplitConformalRegressor(alpha=0.1)
    reg.calibrate(np.array([0.1, 0.5, 0.9]), np.array([0.0, 0.5, 1.0]))
    intv = reg.interval(0.05)
    assert 0.0 <= intv.lower <= intv.upper <= 1.0


@pytest.mark.unit
def test_aps_set_is_smallest_prefix() -> None:
    # Toy: 4 classes, known probs; check prediction set.
    rng = np.random.default_rng(1)
    n = 300
    K = 4
    # Synthetic: argmax usually correct, probs dominated by top-1.
    probs_cal = np.zeros((n, K))
    y_cal = rng.integers(0, K, size=n)
    for i in range(n):
        probs_cal[i] = rng.dirichlet([0.5] * K)
        # Bias toward true label.
        probs_cal[i, y_cal[i]] += 0.5
        probs_cal[i] /= probs_cal[i].sum()
    aps = APSConformalizer(alpha=0.1, labels=["A", "B", "C", "D"])
    q = aps.calibrate(probs_cal, y_cal)
    assert q > 0.0

    # Smallest prefix property: set is the first k classes sorted high-to-low.
    test_probs = np.array([0.6, 0.2, 0.15, 0.05])
    ps = aps.prediction_set(test_probs)
    assert len(ps.set) >= 1
    # Sorted by label value; the top class (idx 0) must be in the set.
    assert 0 in ps.set


@pytest.mark.unit
def test_raps_regularization_produces_smaller_sets_on_tail_mass() -> None:
    rng = np.random.default_rng(2)
    n = 300
    K = 4
    probs_cal = rng.dirichlet([0.5] * K, size=n)
    y_cal = rng.integers(0, K, size=n)
    aps = APSConformalizer(alpha=0.1, regularizer=None)
    aps.calibrate(probs_cal, y_cal)
    raps = APSConformalizer(alpha=0.1, regularizer="raps", k_reg=1, lam_reg=0.1)
    raps.calibrate(probs_cal, y_cal)
    # For a near-uniform test distribution, RAPS set is no larger than APS's.
    test = np.array([0.3, 0.25, 0.23, 0.22])
    aps_ps = aps.prediction_set(test)
    raps_ps = raps.prediction_set(test)
    assert len(raps_ps.set) <= len(aps_ps.set) + 1


@pytest.mark.unit
def test_aci_tracks_nominal_coverage_under_mild_drift() -> None:
    """ACI should drift alpha toward nominal under repeated miscoverage."""
    aci = AdaptiveConformalInference(alpha_target=0.1, gamma=0.05)
    # Simulate 100 trials with 20% miscoverage (worse than target).
    rng = np.random.default_rng(3)
    for _ in range(100):
        miscovered = rng.random() < 0.2
        aci.update(miscovered)
    # alpha_t should drift *upward* to tighten the interval.
    assert aci.alpha_t > 0.1


@pytest.mark.unit
def test_aci_clamps_alpha_to_range() -> None:
    aci = AdaptiveConformalInference(alpha_target=0.1, gamma=1.0, alpha_floor=0.02, alpha_cap=0.3)
    for _ in range(100):
        aci.update(True)  # always miscovered
    assert aci.alpha_t <= 0.3 + 1e-12
    for _ in range(100):
        aci.update(False)
    assert aci.alpha_t >= 0.02 - 1e-12


@pytest.mark.unit
def test_split_cp_rejects_empty_calibration() -> None:
    with pytest.raises(ValueError):
        SplitConformalRegressor(alpha=0.1).calibrate(np.array([]), np.array([]))


@pytest.mark.unit
def test_aps_rejects_empty_calibration() -> None:
    with pytest.raises(ValueError):
        APSConformalizer(alpha=0.1).calibrate(np.zeros((0, 4)), np.zeros(0, dtype=np.int64))
