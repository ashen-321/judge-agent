"""Ensemble BALD aleatoric/epistemic decomposition (design §3.5, §6.4).

The BALD identity (Houlsby 2011; Depeweg 2018; Smith & Gal 2018) is

    H[bar p(y|x)] = (1/K) sum_k H[p_k(y|x)]  +  MI(y; theta | x)
                  = aleatoric_approx         +  epistemic_approx

where ``MI = H[bar p] - (1/K) sum_k H[p_k]``.

CAVEAT (design §3.5 and Wimmer/Nguyen/Huellermeier 2023; Mucsanyi/
Kirchhof/Oh 2024). In our setting {theta_k} is a heterogeneous LLM
ensemble (different families, prompts, temperatures) rather than a
proper posterior q(theta), so the "aleatoric" term CONFLATES true label
noise with model-disagreement artefacts. Report these as
``ensemble-diversity-based`` splits, and always triangulate with
:func:`judge.uncertainty.semantic_entropy.semantic_entropy` and
:func:`judge.uncertainty.perturbation.stability` before routing on
them. This module returns ``BALDResult.caveat`` as metadata so downstream
consumers can propagate the caveat string into the verdict JSON
(``uncertainty_decomposition.caveat``, deploy §6.6).

Inputs are probability matrices of shape (K, L) where K is the ensemble
size and L is the number of discrete label classes. Probabilities along
axis=-1 must sum to 1. For verdict labels L=4; for binary claim verdicts
L=2; the decomposition is class-count-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import structlog

_LOGGER = structlog.get_logger(__name__)


_CAVEAT = (
    "Aleatoric/epistemic split is approximate under heterogeneous LLM "
    "ensembles (Wimmer 2023; Mucsanyi 2024). Triangulate with "
    "semantic_entropy and perturbation_stability before routing."
)


@dataclass(frozen=True)
class BALDResult:
    """Output of :func:`bald`.

    Attributes
    ----------
    aleatoric:
        Approximate aleatoric uncertainty: mean per-member entropy.
        In nats. Conflates true label noise with model-disagreement
        artefacts under heterogeneous ensembles -- see ``caveat``.
    epistemic:
        Approximate epistemic uncertainty: mutual information between
        output and ensemble member. In nats. Lower-bounds true
        posterior disagreement.
    predictive:
        Entropy of the mean distribution (``H[bar p]``). Equals
        ``aleatoric + epistemic``.
    caveat:
        Human-readable caveat string; consumers must propagate this
        into the verdict JSON rather than showing only the bare numbers.
    ensemble_size:
        K, for downstream reporting.
    """

    aleatoric: float
    epistemic: float
    predictive: float
    caveat: str
    ensemble_size: int


def _entropy(p: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy in nats along ``axis``. Zero-log-zero handled."""
    p_safe = np.clip(p, eps, 1.0)
    return -np.sum(p_safe * np.log(p_safe), axis=axis)


def bald(prob_matrices: np.ndarray | list[np.ndarray]) -> BALDResult:
    """Compute ensemble aleatoric/epistemic split via the BALD identity.

    Parameters
    ----------
    prob_matrices:
        Either a ``(K, L)`` ndarray, or a length-K list of length-L
        probability vectors. Each row must sum to ~1 (tolerance 1e-4).

    Returns
    -------
    BALDResult
        Aleatoric and epistemic approximations in nats, plus the
        predictive entropy ``H[bar p]`` and the standard caveat.

    Notes
    -----
    - When ``K = 1``, epistemic uncertainty is exactly 0 by definition
      (no ensemble disagreement possible).
    - When all members emit identical distributions, epistemic is 0 and
      aleatoric equals ``H[p_k]``.
    - Additivity: aleatoric + epistemic == predictive (machine precision).
    """
    probs = np.asarray(prob_matrices, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(
            f"bald() expects a 2D (K, L) array; got shape {probs.shape}."
        )

    K, L = probs.shape
    if K < 1:
        raise ValueError(f"Ensemble size K must be >= 1; got K={K}.")

    row_sums = probs.sum(axis=-1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError(
            f"Each row must sum to 1 (tolerance 1e-4); got sums={row_sums!r}."
        )

    # Mean predictive: H[bar p] = H[(1/K) sum_k p_k]
    mean_p = probs.mean(axis=0)  # (L,)
    h_mean = float(_entropy(mean_p))

    # Aleatoric (approx): (1/K) sum_k H[p_k]
    h_per_k = _entropy(probs, axis=-1)  # (K,)
    aleatoric = float(h_per_k.mean())

    # Epistemic (approx): MI = H[bar p] - (1/K) sum_k H[p_k]
    epistemic = h_mean - aleatoric
    # MI is non-negative in theory; floating-point slop can push it slightly
    # below 0. Clamp.
    if epistemic < 0:
        if epistemic < -1e-9:
            _LOGGER.warning(
                "bald.epistemic.negative",
                epistemic=epistemic,
                K=K,
                L=L,
            )
        epistemic = 0.0

    return BALDResult(
        aleatoric=aleatoric,
        epistemic=epistemic,
        predictive=h_mean,
        caveat=_CAVEAT,
        ensemble_size=K,
    )
