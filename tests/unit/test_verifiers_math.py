"""Unit tests for `judge/verifiers/math_cas.py` — CAS symbolic equivalence
on §7 worked-example style claims."""
from __future__ import annotations

import math

import pytest

from judge.verifiers.math_cas import MathCASVerifier
from schemas.evidence import VerifierStatus


pytestmark = pytest.mark.unit


def test_cas_supports_binomial_square(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("(a + b)**2 = a**2 + 2*a*b + b**2")
    r = v.run(claim, bb, ctx)
    assert r.status == VerifierStatus.SUPPORTED
    assert r.log_likelihood_ratio == pytest.approx(math.log(20.0))


def test_cas_refutes_wrong_identity(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("(a + b)**2 = a**2 + b**2")
    r = v.run(claim, bb, ctx)
    assert r.status == VerifierStatus.REFUTED
    assert r.log_likelihood_ratio < 0


def test_cas_cv_squared_identity(bb, ctx, make_claim_fx):
    """§7.2 worked-example: direct CV^2 = Var / mu^2 check via explicit variance form.

    CAS parses the symbolic equality directly.
    """
    v = MathCASVerifier()
    claim = make_claim_fx("Variance / mu**2 = Variance * mu**(-2)")
    r = v.run(claim, bb, ctx)
    # Algebraically equivalent rewrite.
    assert r.status == VerifierStatus.SUPPORTED


def test_cas_numeric_inequality_true(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("3 + 4 <= 8")
    r = v.run(claim, bb, ctx)
    assert r.status == VerifierStatus.SUPPORTED


def test_cas_numeric_inequality_false(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("3 + 4 > 8")
    r = v.run(claim, bb, ctx)
    assert r.status == VerifierStatus.REFUTED


def test_cas_no_operator_degrades(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("this is just prose with no math")
    r = v.run(claim, bb, ctx)
    assert r.degraded is True
    assert r.status == VerifierStatus.UNVERIFIABLE


def test_cas_simple_distributive_law(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("x * (y + z) = x*y + x*z")
    r = v.run(claim, bb, ctx)
    assert r.status == VerifierStatus.SUPPORTED


def test_cas_difference_of_squares(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("a**2 - b**2 = (a - b) * (a + b)")
    r = v.run(claim, bb, ctx)
    assert r.status == VerifierStatus.SUPPORTED


def test_cas_never_raises_on_malformed(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("@#$%^& = a + b")
    r = v.run(claim, bb, ctx)
    assert r.degraded is True
    assert r.status == VerifierStatus.UNVERIFIABLE


def test_cas_log_lr_clipped(bb, ctx, make_claim_fx):
    v = MathCASVerifier()
    claim = make_claim_fx("1 + 1 = 2")
    r = v.run(claim, bb, ctx)
    assert abs(r.log_likelihood_ratio) <= math.log(20.0) + 1e-9
