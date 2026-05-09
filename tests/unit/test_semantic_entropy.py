"""Tests for judge.uncertainty.semantic_entropy (Appendix C invariants)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pytest

from judge.uncertainty.semantic_entropy import (
    NLIClient,
    NLIVersionMismatch,
    Sample,
    SemEntParams,
    semantic_entropy,
)


pytestmark = pytest.mark.unit


# --- Deterministic mock NLI client ----------------------------------------


@dataclass
class _MockNLI:
    """Deterministic NLI: returns scores from an explicit pair->score table.

    Missing pairs default to 0.0. Bidirectional equivalence is produced by
    symmetric entries.
    """

    scores: dict[tuple[str, str], float]
    revision: str = "mock-rev-1"
    healthy_flag: bool = True

    def healthy(self) -> bool:
        return self.healthy_flag

    def score_pair(self, premise: str, hypothesis: str) -> float:
        return self.scores.get((premise, hypothesis), 0.0)


# --- Invariant §C.9.1: bounds ---------------------------------------------


def test_bounds_all_same():
    samples = [Sample("cat"), Sample("cat"), Sample("cat")]
    nli = _MockNLI(scores={("cat", "cat"): 1.0})
    r = semantic_entropy(samples, nli, SemEntParams())
    assert r.H == pytest.approx(0.0, abs=1e-12)
    assert r.H_norm == pytest.approx(0.0, abs=1e-12)
    assert len(r.clusters) == 1
    assert r.method == "nli"


def test_bounds_all_distinct():
    samples = [Sample(t) for t in ("a", "b", "c", "d")]
    nli = _MockNLI(scores={})  # no entailment anywhere
    r = semantic_entropy(samples, nli, SemEntParams())
    # 4 singleton clusters -> H = log 4, H_norm = 1.0
    assert r.H == pytest.approx(math.log(4), abs=1e-6)
    assert r.H_norm == pytest.approx(1.0, abs=1e-6)
    assert len(r.clusters) == 4


def test_bidirectional_equivalence_merges_cluster():
    # Two paraphrases of "cat sat on mat" + one distinct sample "dog ran away".
    a = Sample("cat sat on mat")
    b = Sample("the feline rested on the mat")
    c = Sample("dog ran away")
    scores = {
        (a.text, b.text): 0.9,
        (b.text, a.text): 0.9,
        # c is unrelated
        (a.text, c.text): 0.05,
        (c.text, a.text): 0.05,
        (b.text, c.text): 0.05,
        (c.text, b.text): 0.05,
    }
    nli = _MockNLI(scores=scores)
    r = semantic_entropy([a, b, c], nli, SemEntParams())
    assert len(r.clusters) == 2  # {a,b}, {c}
    # probs under uniform weighting: 2/3 and 1/3
    assert sorted(r.cluster_probs) == pytest.approx([1 / 3, 2 / 3], abs=1e-9)


# --- §C.9.5: fallback path when NLI unavailable --------------------------


def test_fallback_when_nli_unhealthy():
    samples = [Sample("Same output."), Sample("Same output!!!"), Sample("Different")]
    nli = _MockNLI(scores={}, healthy_flag=False)
    r = semantic_entropy(samples, nli, SemEntParams())
    assert r.method == "string_fallback"
    assert r.nli_revision is None
    # Canonicalization merges the first two ("Same output" + "Same output" after strip).
    assert len(r.clusters) == 2


def test_fallback_when_nli_none():
    samples = [Sample("alpha"), Sample("ALPHA "), Sample("beta")]
    r = semantic_entropy(samples, None, SemEntParams())
    assert r.method == "string_fallback"
    assert len(r.clusters) == 2  # alpha/ALPHA collapse; beta stays


# --- §C.9.4: NLI revision mismatch is a HARD ABORT -----------------------


def test_nli_revision_mismatch_raises():
    samples = [Sample("x"), Sample("y")]
    nli = _MockNLI(scores={}, revision="rev-runtime")
    with pytest.raises(NLIVersionMismatch):
        semantic_entropy(
            samples, nli, SemEntParams(), calibration_nli_revision="rev-cal"
        )


def test_nli_revision_match_ok():
    samples = [Sample("x"), Sample("y")]
    nli = _MockNLI(scores={}, revision="rev-pinned")
    r = semantic_entropy(
        samples, nli, SemEntParams(), calibration_nli_revision="rev-pinned"
    )
    assert r.method == "nli"


# --- §C.5 edge case: K=1 degraded flag -----------------------------------


def test_k_eq_1_degraded():
    samples = [Sample("only")]
    r = semantic_entropy(samples, _MockNLI(scores={}), SemEntParams())
    assert r.degraded is True
    assert r.H == 0.0


def test_k_eq_0_degraded():
    r = semantic_entropy([], _MockNLI(scores={}), SemEntParams())
    assert r.degraded is True


# --- Purity guard (§C.3) -------------------------------------------------


def test_purity_guard_splits_weak_cluster():
    """A weak-linkage cluster should be split by the purity guard."""
    # Three-node graph with each pair just above tau but low overall purity.
    a, b, c = Sample("a"), Sample("b"), Sample("c")
    tau = 0.5
    # All three edges at exactly the threshold; low purity overall.
    scores = {
        (a.text, b.text): 0.51, (b.text, a.text): 0.51,
        (b.text, c.text): 0.51, (c.text, b.text): 0.51,
        (a.text, c.text): 0.0,  (c.text, a.text): 0.0,
    }
    nli = _MockNLI(scores=scores)
    params = SemEntParams(tau_ent=tau, purity_min=0.7)
    r = semantic_entropy([a, b, c], nli, params)
    # Mean symmetric p_ent = (1.02 + 1.02 + 0.0) / 3 = 0.68 < 0.7; guard should split.
    assert len(r.clusters) > 1


# --- Cache behaviour ------------------------------------------------------


def test_cache_reduces_nli_calls():
    samples = [Sample("a"), Sample("b")]
    nli = _MockNLI(scores={("a", "b"): 0.6, ("b", "a"): 0.6})
    cache: dict[tuple[str, str], float] = {}
    r1 = semantic_entropy(samples, nli, SemEntParams(), nli_cache=cache)
    assert r1.nli_calls == 2  # a->b and b->a
    # Second run with same cache should hit -> zero new calls.
    r2 = semantic_entropy(samples, nli, SemEntParams(), nli_cache=cache)
    assert r2.nli_calls == 0


# --- Length-normalized weighting -----------------------------------------


def test_length_normalized_falls_back_when_missing_logprobs():
    samples = [Sample("foo"), Sample("bar")]
    nli = _MockNLI(scores={})
    r = semantic_entropy(
        samples, nli, SemEntParams(weighting="length_normalized")
    )
    # Silently falls back to uniform: 2 distinct clusters, each 1/2.
    assert sorted(r.cluster_probs) == pytest.approx([0.5, 0.5], abs=1e-9)


def test_length_normalized_with_logprobs():
    a = Sample("short", seq_logprob=-0.5, token_len=1)
    b = Sample("also short", seq_logprob=-0.6, token_len=2)
    nli = _MockNLI(scores={})
    r = semantic_entropy(
        [a, b], nli, SemEntParams(weighting="length_normalized")
    )
    assert len(r.cluster_probs) == 2
    assert sum(r.cluster_probs) == pytest.approx(1.0, abs=1e-9)
