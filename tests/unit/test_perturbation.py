"""Tests for judge.uncertainty.perturbation (verdict-invariance probe)."""
from __future__ import annotations

import pytest

from judge.uncertainty.perturbation import stability


pytestmark = pytest.mark.unit


def test_identity_paraphrase_yields_perfect_stability():
    r = stability("Trustworthy", ["Trustworthy"] * 5)
    assert r.stability == 1.0
    assert r.n_perturbations == 5
    assert r.baseline_label == "Trustworthy"
    assert r.epistemic_penalty == 0.0
    assert all(r.agreeing_labels)


def test_all_disagreement_zero_stability():
    r = stability("Trustworthy", ["Likely_Flawed"] * 4)
    assert r.stability == 0.0
    assert r.epistemic_penalty == 1.0


def test_partial_agreement():
    r = stability("Unverified", ["Unverified", "Unverified", "Trustworthy", "Likely_Flawed"])
    assert r.stability == pytest.approx(0.5, abs=1e-12)
    assert r.epistemic_penalty == pytest.approx(0.5, abs=1e-12)
    assert r.agreeing_labels == [True, True, False, False]


def test_empty_perturbations_vacuously_stable():
    """Vacuously stable but reported as degraded via n_perturbations=0."""
    r = stability("X", [])
    assert r.stability == 1.0
    assert r.n_perturbations == 0
    assert r.epistemic_penalty == 0.0


def test_generator_input_accepted():
    gen = (lbl for lbl in ("A", "A", "B"))
    r = stability("A", gen)
    assert r.n_perturbations == 3
    assert r.stability == pytest.approx(2 / 3, abs=1e-12)
