"""Tests for judge.calibration.ece (calibration metrics)."""
from __future__ import annotations

import numpy as np
import pytest

from judge.calibration.ece import (
    binned_ece,
    brier_score,
    class_wise_ece,
    debiased_ece,
    max_calibration_error,
    multiclass_brier_score,
)


pytestmark = pytest.mark.unit


def _perfectly_calibrated(rng, n: int = 2000):
    """Synthetic dataset where confidence matches ground-truth accuracy."""
    confidences = rng.uniform(0.0, 1.0, size=n)
    correctness = (rng.uniform(0.0, 1.0, size=n) < confidences).astype(np.int64)
    return confidences, correctness


def test_perfect_calibration_small_ece():
    rng = np.random.default_rng(7)
    conf, corr = _perfectly_calibrated(rng, n=5000)
    assert binned_ece(conf, corr) < 0.03
    assert debiased_ece(conf, corr) < 0.03


def test_miscalibrated_overconfident_has_larger_ece():
    """A confidence vector that is systematically too high produces a larger ECE."""
    rng = np.random.default_rng(11)
    n = 4000
    conf = rng.uniform(0.8, 1.0, size=n)  # always very confident
    corr = (rng.uniform(0.0, 1.0, size=n) < 0.5).astype(np.int64)  # chance-level correct
    ece = binned_ece(conf, corr)
    dece = debiased_ece(conf, corr)
    assert ece > 0.3, f"expected strong miscalibration, got ECE={ece}"
    # Debiased should be below binned on small bins but within an order of magnitude.
    assert dece < ece + 1e-6
    assert dece > 0.2


def test_debiased_handles_tiny_bins():
    """Debiased ECE should not blow up when bins have size 1 (bias correction > biased)."""
    conf = np.array([0.1, 0.5, 0.9])
    corr = np.array([0, 1, 1])
    r = debiased_ece(conf, corr, n_bins=15)
    assert r >= 0.0
    assert r < 2.0


def test_class_wise_ece_shape():
    rng = np.random.default_rng(3)
    n, C = 500, 4
    probs = rng.dirichlet(alpha=np.ones(C), size=n)
    labels = rng.integers(0, C, size=n)
    cece = class_wise_ece(probs, labels)
    assert 0.0 <= cece <= 1.0


def test_brier_top_label():
    conf = np.array([0.9, 0.1, 0.8, 0.2])
    corr = np.array([1, 0, 1, 0])
    # (0.1^2 + 0.1^2 + 0.2^2 + 0.2^2) / 4 = 0.025
    assert brier_score(conf, corr) == pytest.approx(0.025, abs=1e-9)


def test_multiclass_brier_one_hot_perfect():
    probs = np.eye(4)
    labels = np.arange(4)
    assert multiclass_brier_score(probs, labels) == pytest.approx(0.0, abs=1e-12)


def test_mce_picks_max_deviation():
    rng = np.random.default_rng(1)
    n = 500
    conf = rng.uniform(0, 1, n)
    corr = (rng.uniform(0, 1, n) < conf).astype(np.int64)
    m = max_calibration_error(conf, corr)
    e = binned_ece(conf, corr)
    # MCE is a per-bin max; ECE is a weighted average. max >= average.
    assert m >= e - 1e-9


def test_binned_ece_empty_input_zero():
    assert binned_ece(np.array([]), np.array([])) == 0.0
    assert debiased_ece(np.array([]), np.array([])) == 0.0


def test_binned_ece_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        binned_ece(np.array([0.1, 0.2]), np.array([1]))


def test_known_miscalibrated_synthetic_produces_expected_ece():
    """Hand-crafted case: uniformly 0.8 confidence, 50% accurate -> ECE ~= 0.3."""
    conf = np.full(2000, 0.8)
    # flip coin half the time
    rng = np.random.default_rng(29)
    corr = (rng.uniform(0, 1, 2000) < 0.5).astype(np.int64)
    ece = binned_ece(conf, corr)
    assert ece == pytest.approx(0.3, abs=0.05)
