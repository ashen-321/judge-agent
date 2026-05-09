"""Calibration-error metrics (design §6.1).

Three estimators of expected calibration error:

  * :func:`binned_ece` -- standard M-bin equal-mass ECE. Dashboard only;
    NEVER a release gate (design §6.1: Kumar 2019 + Roelofs 2022 show it
    is a biased, variance-heavy estimator).
  * :func:`debiased_ece` -- Kumar/Liang/Ma 2019 bias-corrected estimator;
    this is the RELEASE-GATE scalar.
  * :func:`class_wise_ece` -- top-label ECE averaged over label classes;
    catches minority-class miscalibration hidden by a global average.

Plus :func:`brier_score` (top-label) and :func:`multiclass_brier_score`
and :func:`max_calibration_error`.

All inputs are numpy arrays. This module is deterministic and pure; no
I/O, no plotting.
"""
from __future__ import annotations

import numpy as np


# --- Helpers --------------------------------------------------------------


def _equal_mass_bin_edges(confidences: np.ndarray, n_bins: int) -> np.ndarray:
    """Return ``n_bins + 1`` quantile-based edges spanning [0, 1].

    Equal-mass bins are preferred over equal-width for variance reasons
    (Roelofs 2022). Duplicate quantiles (frequent in bimodal posteriors)
    collapse to unique sorted edges, so the realized bin count may be
    smaller than ``n_bins``.
    """
    # Clamp to [0, 1] for safety.
    c = np.clip(confidences, 0.0, 1.0)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(c, quantiles)
    edges[0], edges[-1] = 0.0, 1.0
    return np.unique(edges)


def _digitize_bins(confidences: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Assign each confidence to a bin index in [0, len(edges)-2]."""
    # np.digitize with right=False puts edges[0] in bin 0, edges[-1] boundary in last.
    bins = np.digitize(confidences, edges[1:-1], right=False)
    return bins


# --- Binned ECE (dashboard only) ------------------------------------------


def binned_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Standard M-bin equal-mass expected calibration error.

    Parameters
    ----------
    confidences:
        Top-label probabilities in [0, 1], shape ``(n,)``.
    correctness:
        Indicator of whether the top-label prediction matched ground
        truth for each item; shape ``(n,)``, values 0/1.
    n_bins:
        Number of equal-mass bins (default 15 per design §6.1).

    Returns
    -------
    float
        Sum over bins of ``(|B_m|/n) * |acc(B_m) - conf(B_m)|``.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    correctness = np.asarray(correctness, dtype=np.float64)
    if confidences.shape != correctness.shape:
        raise ValueError(
            "binned_ece: confidences and correctness must have the same shape; "
            f"got {confidences.shape} vs {correctness.shape}."
        )
    n = len(confidences)
    if n == 0:
        return 0.0

    edges = _equal_mass_bin_edges(confidences, n_bins)
    bins = _digitize_bins(confidences, edges)
    ece = 0.0
    for b in range(len(edges) - 1):
        mask = bins == b
        count = int(mask.sum())
        if count == 0:
            continue
        acc = float(correctness[mask].mean())
        conf = float(confidences[mask].mean())
        ece += (count / n) * abs(acc - conf)
    return float(ece)


# --- Debiased ECE (Kumar 2019) -------------------------------------------


def debiased_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Debiased ECE estimator (Kumar, Liang & Ma 2019).

    The per-bin squared-difference estimate of (acc - conf)^2 is biased
    at finite n; subtract a plug-in variance estimate per bin to remove
    the leading-order bias. Kumar et al. show this reduces MSE at
    n ~ few thousand by ~order of magnitude over plain binned ECE.

    Formula (per bin m with size n_m):
      ecorr_m = acc_m * (1 - acc_m) / max(n_m - 1, 1)
      biased_m = (conf_m - acc_m)^2
      debiased_m = max(biased_m - ecorr_m, 0)
      debiased_ECE = sum_m (n_m / n) * sqrt(debiased_m)

    We take the positive part to avoid sqrt-of-negative when the bias
    correction over-shoots on small bins.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    correctness = np.asarray(correctness, dtype=np.float64)
    n = len(confidences)
    if n == 0:
        return 0.0
    edges = _equal_mass_bin_edges(confidences, n_bins)
    bins = _digitize_bins(confidences, edges)
    ece = 0.0
    for b in range(len(edges) - 1):
        mask = bins == b
        count = int(mask.sum())
        if count == 0:
            continue
        acc = float(correctness[mask].mean())
        conf = float(confidences[mask].mean())
        biased = (acc - conf) ** 2
        # Variance-correction term (binomial plug-in).
        ecorr = (acc * (1.0 - acc)) / max(count - 1, 1)
        debiased = max(biased - ecorr, 0.0)
        ece += (count / n) * np.sqrt(debiased)
    return float(ece)


# --- Class-wise ECE -------------------------------------------------------


def class_wise_ece(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Per-class ECE averaged across classes (design §6.1, CECE).

    Parameters
    ----------
    probabilities:
        Shape ``(n, C)``; row sums ~1.
    labels:
        Shape ``(n,)``; integer labels in [0, C).

    For each class c we compute a one-vs-rest binned ECE using p(y=c|x)
    as confidence and 1[y==c] as correctness, then average across c.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2:
        raise ValueError(
            f"class_wise_ece: probabilities must be 2D; got shape {p.shape}."
        )
    n, C = p.shape
    if y.shape != (n,):
        raise ValueError(
            f"class_wise_ece: labels shape {y.shape} != (n={n},)."
        )
    per_class = []
    for c in range(C):
        conf_c = p[:, c]
        corr_c = (y == c).astype(np.float64)
        per_class.append(binned_ece(conf_c, corr_c, n_bins=n_bins))
    return float(np.mean(per_class))


# --- Brier & MCE ----------------------------------------------------------


def brier_score(confidences: np.ndarray, correctness: np.ndarray) -> float:
    """Top-label Brier score = (1/n) sum (p_i - y_i)^2."""
    p = np.asarray(confidences, dtype=np.float64)
    y = np.asarray(correctness, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError(
            f"brier_score expects 1D arrays of equal shape; got {p.shape} vs {y.shape}."
        )
    if p.size == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def multiclass_brier_score(
    probabilities: np.ndarray, labels: np.ndarray
) -> float:
    """Multi-class Brier = (1/n) sum_i sum_j (p_ij - y_ij)^2."""
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2:
        raise ValueError(
            f"multiclass_brier_score: 2D probabilities required; got {p.shape}."
        )
    n, C = p.shape
    onehot = np.zeros_like(p)
    onehot[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def max_calibration_error(
    confidences: np.ndarray,
    correctness: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """MCE: max_m |acc(B_m) - conf(B_m)|."""
    c = np.asarray(confidences, dtype=np.float64)
    y = np.asarray(correctness, dtype=np.float64)
    n = len(c)
    if n == 0:
        return 0.0
    edges = _equal_mass_bin_edges(c, n_bins)
    bins = _digitize_bins(c, edges)
    mce = 0.0
    for b in range(len(edges) - 1):
        mask = bins == b
        if not mask.any():
            continue
        diff = abs(c[mask].mean() - y[mask].mean())
        if diff > mce:
            mce = diff
    return float(mce)
