"""Dual conformal layers (design §6.3; deploy §CORE BEHAVIORS 3).

- `SplitConformalRegressor`: nonconformity alpha_j = |hat_S_j - y_j| on
  the conformal split; interval = [S - q_hat, S + q_hat].
- `APSConformalizer`: APS / RAPS prediction sets on ordinal labels
  (Romano-Sesia-Candes 2020). RAPS adds a regularization term that
  penalizes large sets on tail classes.
- `AdaptiveConformalInference`: ACI shadow updater (Gibbs & Candes 2021)
  `alpha_t <- alpha_{t-1} + gamma (miscoverage_indicator - alpha)`.

All three support alpha tightening via `alpha_floor` (deploy
config/default.yaml § policy.alpha_floor). The budget-penalty pipeline
may push alpha up before a label is downgraded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class ConformalInterval:
    """Marginal-coverage interval on a scalar S."""

    lower: float
    upper: float
    alpha: float
    n_cal: int
    q_hat: float
    method: str = "split_conformal_regression"


@dataclass
class PredictionSet:
    """APS/RAPS prediction set on ordinal labels."""

    set: list[int]
    labels: list[str]
    alpha: float
    q_hat: float
    method: str = "APS"
    regularization_k: int | None = None


# ---------------------------------------------------------------------- #
# Regression split-CP on S
# ---------------------------------------------------------------------- #


class SplitConformalRegressor:
    """Marginal split-CP (§6.3.i). Nonconformity |hat_S - y|."""

    def __init__(self, alpha: float = 0.1, alpha_floor: float = 0.01) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")
        self.alpha = alpha
        self.alpha_floor = alpha_floor
        self.q_hat: float | None = None
        self.n_cal: int = 0

    def calibrate(self, s_hat: np.ndarray, y: np.ndarray) -> float:
        """Set q_hat to the ceil((n+1)(1-alpha))/n quantile of |s_hat - y|."""
        s_hat = np.asarray(s_hat, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if s_hat.shape != y.shape:
            raise ValueError(f"shape mismatch: {s_hat.shape} vs {y.shape}")
        n = int(s_hat.size)
        if n == 0:
            raise ValueError("empty calibration set")
        residuals = np.abs(s_hat - y)
        # ceil((n+1)(1-alpha))/n quantile.
        rank = int(math.ceil((n + 1) * (1 - self.alpha)))
        rank = min(max(rank, 1), n)
        sorted_res = np.sort(residuals)
        self.q_hat = float(sorted_res[rank - 1])
        self.n_cal = n
        return self.q_hat

    def interval(
        self, s_point: float, alpha_override: float | None = None
    ) -> ConformalInterval:
        """Return [S - q_hat, S + q_hat] clipped to [0, 1]."""
        if self.q_hat is None:
            raise RuntimeError("calibrate() before interval()")
        alpha = self.alpha if alpha_override is None else max(alpha_override, self.alpha_floor)
        q = self.q_hat
        lo = float(max(0.0, s_point - q))
        hi = float(min(1.0, s_point + q))
        return ConformalInterval(
            lower=lo,
            upper=hi,
            alpha=alpha,
            n_cal=self.n_cal,
            q_hat=q,
        )


# ---------------------------------------------------------------------- #
# APS / RAPS on ordinal labels
# ---------------------------------------------------------------------- #


class APSConformalizer:
    """Adaptive Prediction Sets (Romano-Sesia-Candes 2020).

    Nonconformity: for calibration item (x_j, y_j), sort softmax probs
    high-to-low; record cumulative mass up to and including y_j's rank.
    At inference, prediction set = smallest prefix of sorted classes
    whose cumulative mass >= q_hat.

    RAPS variant (set `regularizer='raps'`): add a tail penalty
    `k_reg * max(0, rank - k_reg + 1)` to the sorted logits before
    computing cumulative mass — this keeps the set small for tail
    classes at the cost of slight over-coverage.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        alpha_floor: float = 0.01,
        regularizer: str | None = None,
        k_reg: int = 1,
        lam_reg: float = 0.01,
        labels: Sequence[str] | None = None,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")
        if regularizer not in (None, "raps", "aps"):
            raise ValueError(f"unknown regularizer={regularizer!r}")
        self.alpha = alpha
        self.alpha_floor = alpha_floor
        self.regularizer = regularizer or "aps"
        self.k_reg = int(k_reg)
        self.lam_reg = float(lam_reg)
        self.labels = list(labels) if labels is not None else []
        self.q_hat: float | None = None
        self.n_cal: int = 0

    def _nonconformity(self, probs: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute nonconformity scores — the cumulative mass up to y."""
        n, K = probs.shape
        # Sort descending.
        order = np.argsort(-probs, axis=1)  # (n, K)
        sorted_probs = np.take_along_axis(probs, order, axis=1)
        # rank of true y in each row (0-indexed).
        true_rank = np.zeros(n, dtype=np.int64)
        for i in range(n):
            # position of y[i] in order[i]
            true_rank[i] = int(np.where(order[i] == y[i])[0][0])
        # APS: sum up to and including y's rank.
        # Introduce a random-tiebreak "U" so calibration & inference are
        # consistent. Implement the standard RSC-APS "randomized" score.
        rng = np.random.default_rng(0)
        u = rng.uniform(size=n)
        scores = np.zeros(n, dtype=np.float64)
        for i in range(n):
            idx_up_to = true_rank[i]
            cum = float(sorted_probs[i, : idx_up_to].sum()) if idx_up_to > 0 else 0.0
            scores[i] = cum + u[i] * float(sorted_probs[i, idx_up_to])
        if self.regularizer == "raps":
            # Tail penalty: lam * max(0, rank - k_reg + 1)
            penalty = self.lam_reg * np.maximum(0, true_rank - (self.k_reg - 1))
            scores = scores + penalty
        return scores

    def calibrate(self, probs: np.ndarray, y: np.ndarray) -> float:
        probs = np.asarray(probs, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if probs.ndim != 2:
            raise ValueError(f"probs must be 2D; got {probs.shape}")
        if probs.shape[0] != y.shape[0]:
            raise ValueError("batch size mismatch")
        n = probs.shape[0]
        if n == 0:
            raise ValueError("empty calibration set")
        scores = self._nonconformity(probs, y)
        # ceil((n+1)(1-alpha))/n quantile.
        rank = int(math.ceil((n + 1) * (1 - self.alpha)))
        rank = min(max(rank, 1), n)
        self.q_hat = float(np.sort(scores)[rank - 1])
        self.n_cal = n
        return self.q_hat

    def prediction_set(
        self,
        probs: np.ndarray,
        alpha_override: float | None = None,
    ) -> PredictionSet:
        """Smallest high-probability prefix with cumulative mass >= q_hat."""
        if self.q_hat is None:
            raise RuntimeError("calibrate() before prediction_set()")
        probs = np.asarray(probs, dtype=np.float64).reshape(-1)
        K = probs.size
        order = np.argsort(-probs)
        cum = 0.0
        chosen: list[int] = []
        for rank, k in enumerate(order):
            chosen.append(int(k))
            penalty = (
                self.lam_reg * max(0, rank - (self.k_reg - 1))
                if self.regularizer == "raps"
                else 0.0
            )
            cum += float(probs[k])
            if cum + penalty >= self.q_hat:
                break
        # Ensure at least one element.
        if not chosen:
            chosen = [int(order[0])]
        # Sort chosen by label order for stable output.
        chosen.sort()
        labels_out = (
            [self.labels[k] for k in chosen]
            if self.labels
            else [str(k) for k in chosen]
        )
        alpha = self.alpha if alpha_override is None else max(alpha_override, self.alpha_floor)
        return PredictionSet(
            set=chosen,
            labels=labels_out,
            alpha=alpha,
            q_hat=self.q_hat,
            method="RAPS" if self.regularizer == "raps" else "APS",
            regularization_k=self.k_reg if self.regularizer == "raps" else None,
        )


# ---------------------------------------------------------------------- #
# Adaptive Conformal Inference (shadow)
# ---------------------------------------------------------------------- #


class AdaptiveConformalInference:
    """ACI online updater (Gibbs-Candes 2021).

    `alpha_t <- alpha_{t-1} + gamma * (indicator[y_t not in C_{t-1}] - alpha_target)`

    Clipped to [alpha_floor, alpha_cap]. Tracks the running alpha and
    coverage estimate so the monitor can compare against split-CP's
    nominal coverage (deploy §CORE BEHAVIORS 4: 2pp / 7d -> switch).
    """

    def __init__(
        self,
        alpha_target: float = 0.1,
        gamma: float = 0.01,
        alpha_floor: float = 0.01,
        alpha_cap: float = 0.5,
    ) -> None:
        if not (0.0 < alpha_target < 1.0):
            raise ValueError(f"alpha_target must be in (0,1); got {alpha_target}")
        self.alpha_target = alpha_target
        self.gamma = gamma
        self.alpha_floor = alpha_floor
        self.alpha_cap = alpha_cap
        self.alpha_t = alpha_target
        self.coverage_count = 0
        self.total_count = 0
        self.trajectory: list[float] = [alpha_target]

    def update(self, miscovered: bool) -> float:
        """One-step ACI update. Returns new alpha_t."""
        indicator = 1.0 if miscovered else 0.0
        self.alpha_t = self.alpha_t + self.gamma * (indicator - self.alpha_target)
        self.alpha_t = max(self.alpha_floor, min(self.alpha_cap, self.alpha_t))
        self.total_count += 1
        if not miscovered:
            self.coverage_count += 1
        self.trajectory.append(self.alpha_t)
        return self.alpha_t

    def empirical_coverage(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.coverage_count / self.total_count

    def coverage_drift_pp(self) -> float:
        """Empirical coverage minus nominal (1-alpha_target), in pct points."""
        if self.total_count == 0:
            return 0.0
        nominal = 1.0 - self.alpha_target
        return 100.0 * (self.empirical_coverage() - nominal)
