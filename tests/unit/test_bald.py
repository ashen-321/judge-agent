"""Tests for judge.uncertainty.bald (ensemble BALD aleatoric/epistemic split)."""
from __future__ import annotations

import numpy as np
import pytest

from judge.uncertainty.bald import bald


pytestmark = pytest.mark.unit


def test_single_member_mi_zero():
    """K=1 -> epistemic (MI) must be exactly 0 by construction."""
    probs = np.array([[0.6, 0.4]])
    r = bald(probs)
    assert r.epistemic == 0.0
    # Aleatoric equals the single member's entropy, equals predictive.
    assert r.aleatoric == pytest.approx(r.predictive, abs=1e-12)


def test_identical_members_mi_zero():
    """When all K members emit identical distributions, MI=0."""
    p = np.array([0.3, 0.4, 0.3])
    probs = np.tile(p, (5, 1))
    r = bald(probs)
    assert r.epistemic == pytest.approx(0.0, abs=1e-12)
    assert r.aleatoric == pytest.approx(-np.sum(p * np.log(p)), abs=1e-12)


def test_disagreeing_members_mi_positive():
    """Sharp disagreement => positive MI (epistemic > 0)."""
    # Member 0 is confident on class 0; member 1 on class 1.
    probs = np.array([[0.99, 0.01], [0.01, 0.99]])
    r = bald(probs)
    assert r.epistemic > 0.1
    # Both members are very sharp => aleatoric (per-member entropy) is tiny.
    assert r.aleatoric < 0.1
    # Additivity to within float precision.
    assert r.aleatoric + r.epistemic == pytest.approx(r.predictive, abs=1e-9)


def test_additivity_general():
    """H[bar p] == aleatoric + epistemic within float precision."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        K = int(rng.integers(2, 8))
        L = int(rng.integers(2, 6))
        raw = rng.random((K, L)) + 0.01
        probs = raw / raw.sum(axis=-1, keepdims=True)
        r = bald(probs)
        assert r.aleatoric + r.epistemic == pytest.approx(r.predictive, abs=1e-9)
        assert r.epistemic >= 0.0
        assert r.aleatoric >= 0.0


def test_rejects_non_normalized():
    """Rows that don't sum to 1 raise ValueError."""
    bad = np.array([[0.5, 0.4], [0.3, 0.3]])
    with pytest.raises(ValueError, match="sum to 1"):
        bald(bad)


def test_rejects_non_2d():
    with pytest.raises(ValueError, match="2D"):
        bald(np.array([0.5, 0.5]))


def test_caveat_string_present():
    """Reports must carry the heterogeneous-ensemble caveat verbatim."""
    r = bald(np.array([[0.5, 0.5], [0.7, 0.3]]))
    assert "approximate" in r.caveat.lower()
    assert "semantic_entropy" in r.caveat or "heterogeneous" in r.caveat.lower()
    assert r.ensemble_size == 2


def test_list_input_accepted():
    """bald() takes either ndarray or list-of-ndarrays."""
    r = bald([np.array([0.4, 0.6]), np.array([0.6, 0.4])])
    assert r.ensemble_size == 2
    assert r.aleatoric >= 0.0
