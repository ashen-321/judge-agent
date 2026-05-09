"""Per-claim salience via reverse PageRank (design §5.1a).

The claim graph `G = (C, E)` has edges pointing from a claim to the
claims that depend on it. A leaf conclusion accumulates mass from every
sub-claim it depends on, while stylistic asides have no inbound mass.

Salience vector:
    alpha = (1 - d) * 1 / |C|  +  d * M^T alpha

with damping `d = 0.85`. `M` is the column-normalized adjacency of the
reversed graph, so `M^T alpha` aggregates mass from dependents into
dependers.

We solve for the stationary distribution by power iteration (converges
geometrically for d < 1), then normalize to max = 1 so `alpha_c in (0, 1]`
for downstream salience-weighted sums (§5.1a).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_DAMPING_SEED = 0.85  # seed only; learned value loaded from calibration artifact
_MAX_ITERS_SEED = 200  # seed only; learned value loaded from calibration artifact
_TOL_SEED = 1e-10  # seed only; learned value loaded from calibration artifact


@dataclass(frozen=True)
class SalienceParams:
    """Reverse PageRank configuration."""

    damping: float = _DAMPING_SEED
    max_iters: int = _MAX_ITERS_SEED
    tol: float = _TOL_SEED


def salience_reverse_pagerank(
    adjacency: np.ndarray,
    params: SalienceParams | None = None,
) -> np.ndarray:
    """Compute per-claim salience via reverse PageRank.

    Parameters
    ----------
    adjacency : np.ndarray, shape (n, n)
        adjacency[i, j] = 1 if claim i *depends on* claim j (edge i -> j
        in the original dependency graph). In this convention, the
        outbound edges of j point to the claims that depend on j; so
        the reversed graph is exactly this matrix, and its column-
        normalized form has entries `M[i, j] = 1 / out_deg(j)` where
        `out_deg(j) = sum_i adjacency[i, j]` — i.e., how many claims
        depend on j. Dangling claims (no dependents) redistribute mass
        uniformly.
    params : SalienceParams | None
        Damping / tolerance / iteration cap. Seeds are loaded from the
        calibration artifact in production.

    Returns
    -------
    np.ndarray, shape (n,)
        `alpha_c in (0, 1]`, scaled so that `alpha.max() == 1`.
    """
    p = params or SalienceParams()
    A = np.asarray(adjacency, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"adjacency must be square; got {A.shape}")
    n = A.shape[0]
    if n == 0:
        return np.zeros(0)

    # Column-normalize A: M[i, j] = A[i, j] / sum_i A[i, j].
    col_sums = A.sum(axis=0)
    dangling = col_sums == 0.0
    # For dangling columns, distribute mass uniformly (standard PageRank).
    M = np.zeros_like(A)
    nonzero = ~dangling
    if nonzero.any():
        M[:, nonzero] = A[:, nonzero] / col_sums[nonzero]
    if dangling.any():
        M[:, dangling] = 1.0 / n

    d = p.damping
    base = (1.0 - d) / n
    alpha = np.full(n, 1.0 / n, dtype=np.float64)
    # Iterate alpha <- (1-d)/n * 1 + d * M alpha. Note: the reverse
    # graph is already encoded in adjacency above, so this one step is
    # correct; "M^T" in the spec text refers to the reversed graph,
    # which we have already constructed.
    for _ in range(p.max_iters):
        nxt = base + d * M @ alpha
        # Re-normalize to sum to 1 for numerical stability.
        s = nxt.sum()
        if s > 0:
            nxt = nxt / s
        if float(np.max(np.abs(nxt - alpha))) < p.tol:
            alpha = nxt
            break
        alpha = nxt

    # Rescale to (0, 1]: salience is a *relative* weight within an axis.
    m = float(alpha.max())
    if m > 0.0:
        alpha = alpha / m
    return alpha


def adjacency_from_claim_graph(
    claim_ids: list[str],
    edges: list[tuple[str, str]],
) -> np.ndarray:
    """Build adjacency matrix from (claim_i, claim_j) dependency edges.

    Convention: `(i, j)` means "claim i depends on claim j". The
    resulting `adjacency[i_idx, j_idx] = 1.0`, matching
    `salience_reverse_pagerank`'s input.
    """
    idx = {cid: i for i, cid in enumerate(claim_ids)}
    n = len(claim_ids)
    A = np.zeros((n, n), dtype=np.float64)
    for i, j in edges:
        if i not in idx or j not in idx:
            continue
        A[idx[i], idx[j]] = 1.0
    return A
