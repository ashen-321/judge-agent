"""Fit conformal quantile tables (design §6.3, §A.3 steps 4-5).

Produces :class:`judge.calibration.ConformalQuantileTable` populated for
the alpha set declared in config/default.yaml::calibration.alpha_targets.

Two flavors (deploy §CORE BEHAVIORS 3 -- both required):

  1. **Regression conformal on S.** Nonconformity ``alpha_j = |S_j - y_j|``
     on calibration items; threshold at the (n+1)(1-alpha)/n quantile.
  2. **Classification conformal on the discrete label.** APS
     (Adaptive Prediction Sets; Romano/Sesia/Candes 2020) + RAPS
     (regularized APS) quantiles on the cumulative sorted-probability
     scores aligned to the true label's rank.

Runtime inference (``judge/verdict/conformal.py``) reads q_hat from the
loaded :class:`CalibrationArtifact` and must NOT recompute these values.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from judge.calibration import ConformalQuantileTable


def _quantile_from_scores(scores: np.ndarray, alpha: float) -> float:
    """Split-CP quantile: ceil((n+1)(1-alpha)) / n quantile of scores.

    Under exchangeability this yields marginal coverage >= 1 - alpha.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("conformal_fit: need at least one score to fit q_hat.")
    # Rank at which to take the quantile. clip so it's a valid index.
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = max(1, min(n, k))
    return float(np.sort(scores)[k - 1])


def fit_regression_q_hat(
    predicted_S: np.ndarray,
    true_S: np.ndarray,
    alphas: Sequence[float],
) -> dict[float, float]:
    """Fit regression-CP q_hat for each alpha.

    Nonconformity = absolute residual on the calibration split.
    """
    pred = np.asarray(predicted_S, dtype=np.float64)
    true = np.asarray(true_S, dtype=np.float64)
    if pred.shape != true.shape or pred.ndim != 1:
        raise ValueError(
            "fit_regression_q_hat: predicted_S and true_S must be 1D of equal length; "
            f"got {pred.shape} vs {true.shape}."
        )
    scores = np.abs(pred - true)
    return {float(a): _quantile_from_scores(scores, a) for a in alphas}


def _aps_scores(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """APS nonconformity = cumulative mass up to and including true label's rank.

    For each item: sort class probabilities descending, then accumulate
    until (inclusive) the rank of the true class. Romano/Sesia/Candes 2020.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n, C = p.shape
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        order = np.argsort(-p[i])  # descending
        cum = np.cumsum(p[i][order])
        # Find rank of the true class in this order.
        rank = int(np.where(order == y[i])[0][0])
        scores[i] = cum[rank]
    return scores


def _raps_scores(
    probabilities: np.ndarray,
    labels: np.ndarray,
    k_reg: int,
    lam_reg: float,
) -> np.ndarray:
    """RAPS nonconformity: APS + regularization that penalises tail-rank inclusions.

    Per Romano/Sesia/Candes 2020, a rank-dependent penalty
    ``lam_reg * max(rank - k_reg + 1, 0)`` is added to the APS score so
    that low-probability tail classes are penalized more heavily.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n, C = p.shape
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        order = np.argsort(-p[i])
        cum = np.cumsum(p[i][order])
        rank = int(np.where(order == y[i])[0][0])
        penalty = lam_reg * max(rank + 1 - k_reg, 0)
        scores[i] = cum[rank] + penalty
    return scores


def fit_aps_q_hat(
    probabilities: np.ndarray,
    labels: np.ndarray,
    alphas: Sequence[float],
) -> dict[float, float]:
    """Fit APS q_hat tables per alpha."""
    scores = _aps_scores(probabilities, labels)
    return {float(a): _quantile_from_scores(scores, a) for a in alphas}


def fit_raps_q_hat(
    probabilities: np.ndarray,
    labels: np.ndarray,
    alphas: Sequence[float],
    *,
    k_reg: int = 1,
    lam_reg: float = 0.1,
) -> dict[float, float]:
    """Fit RAPS q_hat tables per alpha."""
    scores = _raps_scores(probabilities, labels, k_reg, lam_reg)
    return {float(a): _quantile_from_scores(scores, a) for a in alphas}


def build_quantile_table(
    predicted_S: np.ndarray,
    true_S: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
    alphas: Sequence[float],
    *,
    raps_k_reg: int = 1,
    raps_lam: float = 0.1,
) -> ConformalQuantileTable:
    """Populate a :class:`ConformalQuantileTable` end-to-end.

    Parameters
    ----------
    predicted_S, true_S:
        Regression conformal inputs on the conformal split.
    probabilities:
        Shape ``(n, C)`` label probabilities from the ordinal head on
        the conformal split.
    labels:
        True labels, shape ``(n,)``.
    alphas:
        Target miscoverage levels, e.g. ``(0.05, 0.10, 0.15, 0.20)``.
    """
    reg = fit_regression_q_hat(predicted_S, true_S, alphas)
    aps = fit_aps_q_hat(probabilities, labels, alphas)
    raps = fit_raps_q_hat(
        probabilities, labels, alphas, k_reg=raps_k_reg, lam_reg=raps_lam
    )
    return ConformalQuantileTable(
        regression_q_hat=reg,
        aps_q_hat=aps,
        raps_q_hat=raps,
        raps_k_reg=raps_k_reg,
        n_calibration=len(predicted_S),
    )


# --- Empirical coverage (for release-gate checks) ------------------------


def empirical_regression_coverage(
    predicted_S: np.ndarray,
    true_S: np.ndarray,
    q_hat: float,
) -> float:
    """Fraction of items whose |pred - true| <= q_hat."""
    pred = np.asarray(predicted_S, dtype=np.float64)
    true = np.asarray(true_S, dtype=np.float64)
    residuals = np.abs(pred - true)
    return float((residuals <= q_hat).mean())


def empirical_aps_coverage(
    probabilities: np.ndarray,
    labels: np.ndarray,
    q_hat: float,
) -> float:
    """Fraction of items whose APS prediction set contains the true label.

    Uses the same rule as the inference path: sort descending, take the
    smallest prefix with cumulative mass >= q_hat, then check membership.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = p.shape[0]
    covered = 0
    for i in range(n):
        order = np.argsort(-p[i])
        cum = np.cumsum(p[i][order])
        # prediction set = smallest prefix covering >= q_hat.
        k = int(np.searchsorted(cum, q_hat, side="left")) + 1
        k = min(k, len(order))
        pset = set(order[:k].tolist())
        if int(y[i]) in pset:
            covered += 1
    return float(covered / n) if n else 0.0
