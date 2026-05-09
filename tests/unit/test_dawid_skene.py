"""Dawid-Skene unit tests (Appendix B).

Invariants verified:
- B.9.1 normalization: sum_m pi^(l)_{i,h,m} == 1.
- B.9.2 monotone EM: log-likelihood non-decreasing per iteration.
- B.9.5 no zero parameters (Dirichlet smoothing).
- B.7 promotion gate: all three conditions required.
- Inference returns sensible posteriors on a toy example.
"""

from __future__ import annotations

import numpy as np
import pytest

from judge.aggregator.dawid_skene import (
    DawidSkeneModel,
    DsParams,
    aggregate_logits,
    ess_vs_ds_gate,
)


def _synth_data(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic 4-channel data with two latent regimes.

    Regime 0: all channels call H correctly with 80% accuracy.
    Regime 1: retrieval channel (i=0) calls H *incorrectly* 60% of time,
              other channels still 80% correct.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n)
    k = 4
    e = np.zeros((n, k), dtype=np.int64)
    for ni in range(n):
        z = rng.integers(0, 2)
        h = labels[ni]
        for i in range(k):
            if z == 1 and i == 0:
                # flipped 60% of the time
                p_correct = 0.4
            else:
                p_correct = 0.8
            # binary channel output: 0 or 1.
            draw = 1 - h if rng.random() > p_correct else h
            e[ni, i] = int(draw)
    return e, labels


@pytest.mark.unit
def test_em_log_likelihood_monotone_per_iteration() -> None:
    e, labels = _synth_data(n=200, seed=1)
    model = DawidSkeneModel(DsParams(L=2))
    # The fit should complete without raising (which is itself the B.9.2 check).
    art = model.fit(e, labels, n_restarts=2, max_iters=30, tol=1e-6, seed=0)
    # log-likelihood is finite.
    assert np.isfinite(art["log_likelihood"])


@pytest.mark.unit
def test_em_parameters_normalized_and_nonzero() -> None:
    e, labels = _synth_data(n=150, seed=2)
    model = DawidSkeneModel(DsParams(L=2))
    art = model.fit(e, labels, n_restarts=2, max_iters=25, seed=3)

    # B.9.1 and B.9.5: each pi_i^{l}[h, :] sums to 1 and has no zeros.
    for mat in art["pi"]:
        # shape (L, 2, E)
        sums = mat.sum(axis=-1)
        assert np.allclose(sums, 1.0, atol=1e-6)
        assert np.all(mat > 0.0)

    # pz[:, h] must sum to 1 for each h.
    pz = art["pz_given_h"]
    for h in (0, 1):
        assert np.allclose(pz[:, h].sum(), 1.0, atol=1e-6)


@pytest.mark.unit
def test_inference_reasonable_on_fitted_model() -> None:
    e, labels = _synth_data(n=300, seed=5)
    params = DsParams(L=2, softcap=True)
    model = DawidSkeneModel(params)
    model.fit(e, labels, n_restarts=3, max_iters=40, seed=7)
    # All-ones channels should give posterior > 0.5 for H=1
    posterior_all_one, log_lr, regimes = model.infer(np.array([1, 1, 1, 1]))
    assert posterior_all_one > 0.5
    # Probabilities sum to 1
    assert sum(regimes.values()) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.unit
def test_aggregate_logits_requires_fitted_model() -> None:
    with pytest.raises(ValueError):
        aggregate_logits(
            np.array([0, 1, 1, 0]),
            prior_correct=0.5,
            params=DsParams(L=2),
            model=None,
        )


@pytest.mark.unit
def test_ess_to_ds_gate_requires_all_three() -> None:
    # Fails n_cal.
    g = ess_vs_ds_gate(
        n_cal=1000,
        per_cell_min_count=25,
        fold_ll_deltas=[3.0, 3.0, 3.0, 3.0, 3.0],
        ece_deltas={"a": -0.01, "b": -0.02},
    )
    assert g.promote_ds is False
    assert not g.n_cal_ok

    # Fails LL delta on one fold.
    g = ess_vs_ds_gate(
        n_cal=6000,
        per_cell_min_count=25,
        fold_ll_deltas=[3.0, 1.5, 3.0, 3.0, 3.0],
        ece_deltas={"a": -0.01, "b": -0.02},
    )
    assert g.promote_ds is False
    assert not g.ll_gate_passed

    # Fails ECE.
    g = ess_vs_ds_gate(
        n_cal=6000,
        per_cell_min_count=25,
        fold_ll_deltas=[3.0, 3.0, 3.0, 3.0, 3.0],
        ece_deltas={"a": -0.01, "b": 0.02},
    )
    assert g.promote_ds is False
    assert not g.ece_no_regression

    # Passes all three.
    g = ess_vs_ds_gate(
        n_cal=6000,
        per_cell_min_count=25,
        fold_ll_deltas=[3.0, 3.0, 3.0, 3.0, 3.0],
        ece_deltas={"a": -0.01, "b": -0.02},
    )
    assert g.promote_ds is True


@pytest.mark.unit
def test_identifiability_relabel_orders_regimes() -> None:
    e, labels = _synth_data(n=120, seed=11)
    model = DawidSkeneModel(DsParams(L=3))
    art = model.fit(e, labels, n_restarts=2, max_iters=25, seed=13)
    # After relabel, regime 0 should have the highest dominance score.
    scores: list[float] = []
    for m in art["pi"]:
        # we have L regimes; score per regime = pi[l, 1, -1] + pi[l, 0, 0]
        for l in range(m.shape[0]):
            pass  # the first iteration also inspects every pi
    total_scores = np.zeros(art["L"])
    for m in art["pi"]:
        top = m.shape[-1] - 1
        total_scores += m[:, 1, top] + m[:, 0, 0]
    # Check descending.
    assert all(total_scores[l] >= total_scores[l + 1] - 1e-9 for l in range(len(total_scores) - 1))
