"""Effective-sample-size scaling aggregator (design §2.4).

Implements the default aggregator:

- `N_eff = k / ((1/k) Sigma_ij Sigma_ij)`, where Sigma is a Pearson
  correlation matrix estimated on the calibration split and shipped in
  the `CalibrationArtifact`.
- Aggregation in logit space:
    logit P = logit pi_0 + (N_eff / k) * Sigma_i ell_i
  with a channel-count-aware soft-cap:
    tau = log(20) * sqrt(N_eff)
    sum_tilde = tau * tanh((N_eff / k) * Sigma ell / tau)

With Sigma = I, N_eff = k and the update recovers the naive sum; with
fully correlated channels Sigma = J, N_eff = 1. The soft-cap prevents a
single channel from dominating and also prevents post-cap pile-on from
many correlated channels.

All thresholds here (cap factor, prior, Sigma) are seeds or loaded from
the calibration artifact; nothing is hard-coded into production decisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict

import numpy as np

# log(20) is the per-channel cap from the literature; kept as a seed
# here. The effective system-level cap is tau * sqrt(N_eff) and the tau
# scalar is the only place this constant enters the production path.
_LOG20_SEED = math.log(20.0)  # seed only; learned value loaded from calibration artifact


class AggregationResult(TypedDict):
    """Stable inter-cluster contract for every aggregator kind.

    - `posterior`: P(correct | evidence), in (0, 1).
    - `log_lr_joint`: the capped, ESS-scaled logit delta added to the prior.
    - `n_eff`: effective number of independent channels.
    - `regime_posteriors`: populated only under Dawid-Skene; `None` here.
    """

    posterior: float
    log_lr_joint: float
    n_eff: float
    regime_posteriors: dict[str, float] | None


@dataclass(frozen=True)
class EssParams:
    """ESS-scaling parameters.

    - `sigma`: Pearson correlation matrix of channel log-LRs from the
      calibration set (shape (k, k), symmetric, unit diagonal). If
      `None`, it defaults to the identity — the naive-sum baseline. In
      production this is always populated from the calibration artifact.
    - `cap_log_factor`: the per-channel absolute cap expressed as log(x);
      default `log(20)`. This is a seed — the learned value is loaded
      from the calibration artifact.
    - `softcap`: whether to apply the tanh soft-cap (default True).
    """

    sigma: np.ndarray | None = None
    cap_log_factor: float = _LOG20_SEED  # seed only; learned value loaded from calibration artifact
    softcap: bool = True


def _effective_sample_size(sigma: np.ndarray) -> float:
    """Compute N_eff = k / ((1/k) Sigma_ij Sigma_ij).

    This is the closed form of (1^T 1)^2 / (1^T Sigma 1) with w = 1/k.
    For Sigma = I the result is k; for Sigma = J (all-ones) the result
    is 1. Numerical guard: clamp denominator to >= 1e-9.
    """
    k = sigma.shape[0]
    if k == 0:
        return 0.0
    mean_rho = float(sigma.sum()) / (k * k)
    # mean_rho == 1/k*sigma_ij/k = (1/k^2) sum_ij; the spec writes the
    # same quantity as (1/k) sum_ij / k.
    denom = max(mean_rho, 1e-9)
    return 1.0 / denom


def _softcap(x: float, tau: float) -> float:
    """Symmetric tanh soft-cap to [-tau, tau]."""
    if tau <= 0.0:
        return 0.0
    return tau * math.tanh(x / tau)


def aggregate_logits(
    log_lrs: np.ndarray,
    prior_correct: float,
    params: EssParams | None = None,
) -> AggregationResult:
    """Apply ESS-scaling + softcap (§2.4).

    Parameters
    ----------
    log_lrs : np.ndarray, shape (k,)
        Per-channel log-likelihood ratios. If empty, returns the prior.
    prior_correct : float
        Class prior P(H=1) in (0, 1).
    params : EssParams | None
        Calibration-derived parameters. If None, defaults to identity
        Sigma and `cap_log_factor = log(20)`.

    Returns
    -------
    AggregationResult
        `{posterior, log_lr_joint, n_eff, regime_posteriors=None}`.
    """
    if params is None:
        params = EssParams()

    log_lrs = np.asarray(log_lrs, dtype=np.float64).reshape(-1)
    k = int(log_lrs.shape[0])
    if k == 0:
        return AggregationResult(
            posterior=float(prior_correct),
            log_lr_joint=0.0,
            n_eff=0.0,
            regime_posteriors=None,
        )

    sigma = params.sigma
    if sigma is None:
        sigma = np.eye(k, dtype=np.float64)
    elif sigma.shape != (k, k):
        raise ValueError(
            f"sigma shape {sigma.shape} does not match channel count {k}"
        )
    # Guarantee unit diagonal for Pearson correlation.
    if not np.allclose(np.diag(sigma), 1.0, atol=1e-6):
        raise ValueError("sigma must have unit diagonal (Pearson correlation)")

    n_eff = _effective_sample_size(sigma)
    raw_sum = float(log_lrs.sum())
    scaled = (n_eff / k) * raw_sum

    if params.softcap:
        tau = params.cap_log_factor * math.sqrt(max(n_eff, 0.0))
        log_lr_joint = _softcap(scaled, tau)
    else:
        log_lr_joint = scaled

    # Prior in logit space.
    p0 = min(max(float(prior_correct), 1e-9), 1 - 1e-9)
    prior_logit = math.log(p0 / (1 - p0))
    logit_post = prior_logit + log_lr_joint
    posterior = 1.0 / (1.0 + math.exp(-logit_post))

    return AggregationResult(
        posterior=posterior,
        log_lr_joint=log_lr_joint,
        n_eff=float(n_eff),
        regime_posteriors=None,
    )


def pearson_correlation_from_samples(x: np.ndarray) -> np.ndarray:
    """Estimate Sigma (Pearson correlation) from calibration log-LR samples.

    Parameters
    ----------
    x : np.ndarray, shape (n_calibration_items, k)

    Returns
    -------
    np.ndarray, shape (k, k)
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected 2D array, got shape {x.shape}")
    # np.corrcoef with rowvar=False: features on columns.
    c = np.corrcoef(x, rowvar=False)
    # Clamp to [-1, 1] for numerical safety.
    return np.clip(c, -1.0, 1.0)
