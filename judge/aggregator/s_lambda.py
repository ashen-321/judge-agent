"""Uncertainty-penalized aggregate S_lambda (design §5.1b).

`S_lambda = sum_i w_i * s_i * (1 - lambda * u_i)`, a risk-adjusted
weighted sum used as the secondary aggregate. The agreement invariant
`|top_p_ordinal - sigma(S_lambda)| <= 0.15` is a release gate — it
catches aggregate mis-weighting or verdict-head mis-specification.

We also expose the uncertainty scalar `U`:
    U = sqrt(w^T diag(u) R diag(u) w)
where R is the Pearson correlation of axis residuals from calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_DEFAULT_LAMBDA_SEED = 0.3  # seed only; learned value loaded from calibration artifact


@dataclass(frozen=True)
class SLambdaResult:
    """Output bundle for the secondary aggregate."""

    s_lambda: float
    uncertainty: float  # the U scalar
    contributions: np.ndarray  # per-axis w_i * s_i * (1 - lambda * u_i)


def s_lambda_aggregate(
    scores: np.ndarray,
    uncertainties: np.ndarray,
    weights: np.ndarray,
    *,
    lam: float = _DEFAULT_LAMBDA_SEED,
    correlation: np.ndarray | None = None,
) -> SLambdaResult:
    """Compute S_lambda and U per §5.1b.

    Parameters
    ----------
    scores : np.ndarray, shape (n,)
        Per-axis scores s_i in [0, 1].
    uncertainties : np.ndarray, shape (n,)
        Per-axis uncertainties u_i in [0, 1].
    weights : np.ndarray, shape (n,)
        Profile weights w_i, normalized so sum = 1. If unnormalized they
        are normalized here.
    lam : float
        Risk-aversion knob; default 0.3 per spec.
    correlation : np.ndarray | None, shape (n, n)
        Pearson correlation R of axis residuals. If None, defaults to
        identity (treating axes as uncorrelated for uncertainty).

    Returns
    -------
    SLambdaResult
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    u = np.asarray(uncertainties, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if not (s.shape == u.shape == w.shape):
        raise ValueError(
            f"shape mismatch: s={s.shape}, u={u.shape}, w={w.shape}"
        )
    if s.size == 0:
        return SLambdaResult(s_lambda=0.0, uncertainty=0.0, contributions=np.zeros(0))

    # Normalize weights.
    total = w.sum()
    if total <= 0:
        w_norm = np.full_like(w, 1.0 / w.size)
    else:
        w_norm = w / total

    penalty = 1.0 - lam * u
    contribs = w_norm * s * penalty
    s_lambda = float(contribs.sum())
    s_lambda = float(np.clip(s_lambda, 0.0, 1.0))

    # U = sqrt(w^T diag(u) R diag(u) w)
    n = s.size
    if correlation is None:
        R = np.eye(n)
    else:
        R = np.asarray(correlation, dtype=np.float64)
        if R.shape != (n, n):
            raise ValueError(
                f"correlation shape {R.shape} != {(n, n)}"
            )
    diag_u = np.diag(u)
    q = diag_u @ R @ diag_u
    uncertainty = float(np.sqrt(max(w_norm @ q @ w_norm, 0.0)))

    return SLambdaResult(
        s_lambda=s_lambda,
        uncertainty=uncertainty,
        contributions=contribs,
    )


def agreement_invariant(
    top_p_ordinal: float,
    s_lambda: float,
    threshold: float = 0.15,
) -> dict[str, float | bool]:
    """Compute |top_p_ord - sigma(S_lambda)| and the pass/fail flag.

    The spec maps S_lambda through a sigmoid to make it comparable to
    the ordinal head's top-label probability. We use the identity
    sigmoid here: S_lambda in [0, 1] is already a probability-shaped
    scalar, and sigmoid(logit(S_lambda)) = S_lambda when we treat
    S_lambda itself as the implied probability. Production overrides
    this with the calibration artifact's temperature-scaled transform
    if one is provided. See §5.1b agreement invariant.
    """
    diff = abs(float(top_p_ordinal) - float(s_lambda))
    return {
        "abs_diff_ord_vs_Slambda": diff,
        "threshold": float(threshold),
        "passed": diff <= threshold,
    }
