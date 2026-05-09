"""Dawid-Skene hierarchical latent-truth aggregator (design Appendix B, §12).

Simpson-2013 variant: introduce a discrete shared latent factor
`z in {1,...,L}` capturing correlated-failure regimes. Channels are
conditionally independent given both `H` (truth) and `z`.

Because H is OBSERVED on the calibration set, EM fits only `z` as
latent; this is the "supervised DS" stable form. See §B.2.

Public entry points:
- `DawidSkeneModel.fit(e, labels)` — EM fit with random restarts,
  Dirichlet smoothing, diagonal-dominance relabel.
- `DawidSkeneModel.infer(e_star)` — posterior P(H=1 | e*) and joint
  log-LR (§B.4), plus regime posteriors.
- `aggregate_logits(...)` — stable signature shared with ESS.
- `ess_vs_ds_gate(...)` — §B.7 three-condition promotion rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TypedDict

import numpy as np

from judge.aggregator.ess_scaling import AggregationResult, _softcap

_LOG20_SEED = math.log(20.0)  # seed only; learned value loaded from calibration artifact

# Default hyperparameters (seeds; learned values loaded from calibration artifact).
_DEFAULT_L_SEED = 3  # seed only; learned value loaded from calibration artifact
_DEFAULT_DIRICHLET_ALPHA_SEED = 1.0  # seed only; learned value loaded from calibration artifact
_DEFAULT_N_RESTARTS_SEED = 10  # seed only; learned value loaded from calibration artifact
_DEFAULT_MAX_ITERS_SEED = 200  # seed only; learned value loaded from calibration artifact
_DEFAULT_LL_TOL_SEED = 1e-4  # seed only; learned value loaded from calibration artifact


@dataclass(frozen=True)
class DsParams:
    """Configuration for the DS aggregator at inference.

    - `L`: number of latent regimes (default 3, per §B.1).
    - `cap_log_factor`: absolute cap for the joint log-LR.
    - `softcap`: whether to apply tanh soft-cap.
    - `n_channels`, `n_levels`, `bin_edges_per_channel`: discretization
      metadata for continuous channels (§B.6). `bin_edges_per_channel`
      is a list of length k, each entry a monotone np.ndarray of bin
      edges that produce `n_levels[i]` discrete levels.
    """

    L: int = _DEFAULT_L_SEED
    cap_log_factor: float = _LOG20_SEED
    softcap: bool = True
    n_channels: int = 0
    n_levels: tuple[int, ...] = ()
    bin_edges_per_channel: tuple[tuple[float, ...], ...] = ()


class _EMArtifact(TypedDict):
    """Parameters produced by EM fitting."""

    # Shapes:
    # pz_given_h : (L, 2)                   p(z=l | H=h)
    # pi         : list[np.ndarray]         per channel i, shape (L, 2, E_i)
    # pi_class   : float                    P(H=1)
    pz_given_h: np.ndarray
    pi: list[np.ndarray]
    pi_class: float
    log_likelihood: float
    L: int


def _discretize(value: float, edges: np.ndarray) -> int:
    """Assign a value to one of len(edges)+1 bins using np.searchsorted.

    edges = [0.2, 0.4, 0.6, 0.8] for the default 5-bin layout in §B.6.
    Values are clipped to [0, 1] before binning.
    """
    v = float(np.clip(value, 0.0, 1.0))
    idx = int(np.searchsorted(edges, v, side="right"))
    return idx


class DawidSkeneModel:
    """Supervised Simpson-2013 DS with discrete shared latent.

    See `fit` for EM + restarts, `infer` for the inference formula
    (§B.4), `aggregate_logits` for the stable inter-cluster shim.
    """

    def __init__(self, params: DsParams | None = None) -> None:
        self.params: DsParams = params or DsParams()
        self.artifact: _EMArtifact | None = None

    # ------------------------------------------------------------------ #
    # FIT
    # ------------------------------------------------------------------ #

    def fit(
        self,
        e: np.ndarray,
        labels: np.ndarray,
        *,
        n_restarts: int = _DEFAULT_N_RESTARTS_SEED,
        max_iters: int = _DEFAULT_MAX_ITERS_SEED,
        tol: float = _DEFAULT_LL_TOL_SEED,
        seed: int = 0,
    ) -> _EMArtifact:
        """Fit the Simpson-2013 model with `L` regimes.

        Parameters
        ----------
        e : np.ndarray of int, shape (N, k)
            Discretized channel outputs. Each column i uses levels
            `0..n_levels[i]-1`.
        labels : np.ndarray of int, shape (N,)
            Ground-truth H in {0, 1}.
        n_restarts : int
            Random restarts; best (highest log-likelihood) fit is kept.
        max_iters : int
            Per-restart EM iteration cap (§B.2: hard cap 200).
        tol : float
            Relative change in log-likelihood to declare convergence.
        seed : int
            Base RNG seed; restart r uses seed (seed + r).

        Returns
        -------
        _EMArtifact
            With log-likelihood, parameters, and number of regimes.
        """
        e = np.asarray(e, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.int64)
        if e.ndim != 2:
            raise ValueError(f"expected 2D e; got shape {e.shape}")
        n_items, k = e.shape
        if labels.shape != (n_items,):
            raise ValueError(
                f"labels shape {labels.shape} != (N,) with N={n_items}"
            )
        n_levels = self._infer_n_levels(e)
        L = self.params.L
        alpha0 = _DEFAULT_DIRICHLET_ALPHA_SEED

        best: _EMArtifact | None = None
        for r in range(n_restarts):
            rng = np.random.default_rng(seed + r)
            pz, pi = self._init_params(e, labels, L, n_levels, rng, alpha0)
            ll_prev = -np.inf
            ll = -np.inf
            for it in range(max_iters):
                # E-step: gamma[n, l] = responsibility for item n, regime l
                gamma = self._e_step(e, labels, pz, pi, L)
                # M-step: update params
                pz, pi = self._m_step(e, labels, gamma, L, n_levels, alpha0)
                # Observed-data LL
                ll_new = self._observed_log_likelihood(e, labels, pz, pi, L)
                # §B.9 invariant: monotone non-decreasing; violations > 1e-10 abort.
                if ll_new + 1e-10 < ll and it > 0:
                    raise RuntimeError(
                        f"EM non-monotone at iter {it}: "
                        f"LL went from {ll:.6f} to {ll_new:.6f}"
                    )
                if math.isfinite(ll_new) and math.isfinite(ll):
                    denom = max(abs(ll), 1.0)
                    if abs(ll_new - ll) / denom < tol and it > 0:
                        ll = ll_new
                        break
                ll_prev = ll
                ll = ll_new
            # post-hoc: enforce diagonal-dominance ordering
            pz, pi = self._relabel_for_identifiability(pz, pi)
            pi_class = float(labels.mean())
            candidate: _EMArtifact = {
                "pz_given_h": pz,
                "pi": pi,
                "pi_class": pi_class,
                "log_likelihood": float(ll),
                "L": L,
            }
            if best is None or candidate["log_likelihood"] > best["log_likelihood"]:
                best = candidate

        assert best is not None
        self.artifact = best
        return best

    # ---- EM helpers --------------------------------------------------- #

    @staticmethod
    def _infer_n_levels(e: np.ndarray) -> list[int]:
        """Per-column max + 1 so level 0 is always valid."""
        if e.shape[0] == 0:
            return [0] * e.shape[1]
        return [int(e[:, i].max()) + 1 for i in range(e.shape[1])]

    @staticmethod
    def _pooled_confusion(
        e: np.ndarray,
        labels: np.ndarray,
        n_levels: list[int],
    ) -> list[np.ndarray]:
        """Empirical pi_i[h, m] without regimes (used for init)."""
        k = e.shape[1]
        out: list[np.ndarray] = []
        for i in range(k):
            mat = np.zeros((2, n_levels[i]), dtype=np.float64)
            for h in (0, 1):
                mask = labels == h
                if not mask.any():
                    mat[h] = np.full(n_levels[i], 1.0 / n_levels[i])
                    continue
                counts = np.bincount(e[mask, i], minlength=n_levels[i])
                total = counts.sum()
                if total == 0:
                    mat[h] = np.full(n_levels[i], 1.0 / n_levels[i])
                else:
                    mat[h] = counts / total
            out.append(mat)
        return out

    def _init_params(
        self,
        e: np.ndarray,
        labels: np.ndarray,
        L: int,
        n_levels: list[int],
        rng: np.random.Generator,
        alpha0: float,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """§B.3 initialization — multiplicative noise on pooled confusion."""
        pz = np.full((L, 2), 1.0 / L)
        pooled = self._pooled_confusion(e, labels, n_levels)
        pi: list[np.ndarray] = []
        for i, mat in enumerate(pooled):
            # mat: (2, n_levels[i]); tile to (L, 2, n_levels[i]) with multiplicative noise.
            tile = np.broadcast_to(mat, (L, 2, n_levels[i])).copy()
            noise = rng.uniform(0.8, 1.2, size=tile.shape)
            tile = tile * noise
            # add small alpha0 smoothing so no cell is zero
            tile = tile + alpha0 / max(n_levels[i], 1)
            tile = tile / tile.sum(axis=-1, keepdims=True)
            pi.append(tile)
        return pz, pi

    @staticmethod
    def _e_step(
        e: np.ndarray,
        labels: np.ndarray,
        pz: np.ndarray,
        pi: list[np.ndarray],
        L: int,
    ) -> np.ndarray:
        """Compute gamma[n, l] = P(z=l | H^n, e^n)."""
        n_items, k = e.shape
        # log p(z=l | H^n) + sum_i log pi_i^{l}[H^n, e_i^n]
        log_gamma = np.zeros((n_items, L))
        for n in range(n_items):
            h = int(labels[n])
            log_gamma[n] = np.log(np.maximum(pz[:, h], 1e-300))
            for i in range(k):
                log_gamma[n] += np.log(np.maximum(pi[i][:, h, e[n, i]], 1e-300))
        # Softmax across regimes
        log_gamma -= log_gamma.max(axis=1, keepdims=True)
        gamma = np.exp(log_gamma)
        gamma /= gamma.sum(axis=1, keepdims=True)
        return gamma

    @staticmethod
    def _m_step(
        e: np.ndarray,
        labels: np.ndarray,
        gamma: np.ndarray,
        L: int,
        n_levels: list[int],
        alpha0: float,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Soft-counted M-step with Dirichlet smoothing (§B.2)."""
        n_items, k = e.shape
        # p(z=l | H=h)
        pz = np.zeros((L, 2))
        for h in (0, 1):
            mask = labels == h
            n_h = int(mask.sum())
            # alpha0 numerator, L*alpha0 denominator
            if n_h == 0:
                pz[:, h] = 1.0 / L
            else:
                num = alpha0 + gamma[mask].sum(axis=0)
                pz[:, h] = num / (L * alpha0 + n_h)

        # pi_i^{l}[h, m]
        pi: list[np.ndarray] = []
        for i in range(k):
            mat = np.zeros((L, 2, n_levels[i]))
            for h in (0, 1):
                mask = labels == h
                if not mask.any():
                    mat[:, h, :] = 1.0 / n_levels[i]
                    continue
                sub_e = e[mask, i]
                sub_gamma = gamma[mask]
                for m in range(n_levels[i]):
                    m_mask = sub_e == m
                    num = alpha0 + sub_gamma[m_mask].sum(axis=0)
                    mat[:, h, m] = num
                denom = n_levels[i] * alpha0 + sub_gamma.sum(axis=0)
                # Broadcast (L,) over m axis
                mat[:, h, :] /= denom[:, None]
            pi.append(mat)
        return pz, pi

    @staticmethod
    def _observed_log_likelihood(
        e: np.ndarray,
        labels: np.ndarray,
        pz: np.ndarray,
        pi: list[np.ndarray],
        L: int,
    ) -> float:
        """Sum_n log Sigma_l p(z=l|H^n) prod_i pi_i^{l}[H^n, e_i^n]."""
        n_items, k = e.shape
        total = 0.0
        for n in range(n_items):
            h = int(labels[n])
            log_terms = np.log(np.maximum(pz[:, h], 1e-300))
            for i in range(k):
                log_terms = log_terms + np.log(np.maximum(pi[i][:, h, e[n, i]], 1e-300))
            # log-sum-exp across L
            m = log_terms.max()
            total += m + math.log(np.exp(log_terms - m).sum())
        return float(total)

    @staticmethod
    def _relabel_for_identifiability(
        pz: np.ndarray,
        pi: list[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """§B.3: order regimes by non-increasing diagonal dominance.

        Score regime l by sum_i pi_i^{l}[1, highest_idx] + pi_i^{l}[0, 0].
        We use 'highest vs lowest' level as a proxy for "correct pattern"
        when outputs are discretized (§B.6); this gives a well-defined
        ordering that makes regime id 1 = most-trustworthy.
        """
        L = pz.shape[0]
        scores = np.zeros(L)
        for i, mat in enumerate(pi):
            # mat shape: (L, 2, E_i); E_i levels.
            top_level = mat.shape[-1] - 1
            scores += mat[:, 1, top_level] + mat[:, 0, 0]
        order = np.argsort(-scores)  # descending
        pz_new = pz[order]
        pi_new = [m[order] for m in pi]
        return pz_new, pi_new

    # ------------------------------------------------------------------ #
    # INFERENCE
    # ------------------------------------------------------------------ #

    def infer(
        self,
        e_star: np.ndarray,
    ) -> tuple[float, float, dict[str, float]]:
        """Return (posterior, joint_log_lr, regime_posteriors).

        §B.4 formula, log-sum-exp in both numerator and denominator.
        """
        if self.artifact is None:
            raise RuntimeError("DawidSkeneModel.infer called before fit")
        art = self.artifact
        pz = art["pz_given_h"]
        pi = art["pi"]
        pi_class = art["pi_class"]
        L = art["L"]

        e_star = np.asarray(e_star, dtype=np.int64).reshape(-1)
        k = int(e_star.shape[0])

        # log p(e*, z=l | H=h) for h=0,1 — before multiplying by class prior.
        log_num = np.log(np.maximum(pz[:, 1], 1e-300))
        log_den = np.log(np.maximum(pz[:, 0], 1e-300))
        for i in range(k):
            log_num = log_num + np.log(np.maximum(pi[i][:, 1, e_star[i]], 1e-300))
            log_den = log_den + np.log(np.maximum(pi[i][:, 0, e_star[i]], 1e-300))

        # Marginalize z.
        lse_num = _log_sum_exp(log_num)
        lse_den = _log_sum_exp(log_den)
        log_lr = lse_num - lse_den

        # Soft-cap to be consistent with the ESS path (§B.4 tail).
        if self.params.softcap:
            # n_eff proxy: use L regimes as the information count; this
            # mirrors ESS's "effective channel count" idea for tau.
            tau = self.params.cap_log_factor * math.sqrt(L)
            log_lr = _softcap(log_lr, tau)

        # Posterior with class prior.
        p0 = min(max(pi_class, 1e-9), 1 - 1e-9)
        prior_logit = math.log(p0 / (1 - p0))
        posterior = 1.0 / (1.0 + math.exp(-(prior_logit + log_lr)))

        # Regime posterior under H* = argmax posterior.
        h_star = 1 if posterior >= 0.5 else 0
        log_r = log_num if h_star == 1 else log_den
        reg_probs = np.exp(log_r - log_r.max())
        reg_probs /= reg_probs.sum()
        regime_posteriors = {f"regime_{l}": float(reg_probs[l]) for l in range(L)}

        return posterior, log_lr, regime_posteriors


def _log_sum_exp(x: np.ndarray) -> float:
    m = float(x.max())
    return m + math.log(float(np.exp(x - m).sum()))


# ---------------------------------------------------------------------- #
# Stable shim for the top-level aggregator (§B.8)
# ---------------------------------------------------------------------- #


def aggregate_logits(
    evidence: np.ndarray,
    prior_correct: float,
    params: DsParams,
    model: DawidSkeneModel | None = None,
) -> AggregationResult:
    """DS-path companion to `ess_scaling.aggregate_logits`.

    Parameters
    ----------
    evidence : np.ndarray of int, shape (k,)
        Discretized channel outputs for the one claim being scored.
    prior_correct : float
        Unused; DS uses the calibration-set class prior recorded in the
        fitted artifact. Accepted for signature compatibility.
    params : DsParams
        Inference configuration (L, softcap, cap_log_factor).
    model : DawidSkeneModel
        Fitted model. Required at inference.

    Returns
    -------
    AggregationResult
    """
    if model is None:
        raise ValueError("DawidSkene aggregate_logits requires a fitted model")
    posterior, log_lr, regime_posteriors = model.infer(evidence)
    return AggregationResult(
        posterior=posterior,
        log_lr_joint=log_lr,
        n_eff=float(params.L),
        regime_posteriors=regime_posteriors,
    )


# ---------------------------------------------------------------------- #
# §B.7 promotion gate
# ---------------------------------------------------------------------- #


@dataclass
class DsEssGateEvaluation:
    """Three-condition check, §B.7."""

    n_cal_ok: bool
    held_out_ll_delta: float  # DS - ESS, averaged over folds
    ll_gate_passed: bool  # per-fold: > 2 nats
    ece_no_regression: bool  # class-wise ECE non-regression
    promote_ds: bool

    @property
    def reason(self) -> str:
        bits = []
        if not self.n_cal_ok:
            bits.append("n_cal<5000 or per-cell counts below 20")
        if not self.ll_gate_passed:
            bits.append(f"LL delta {self.held_out_ll_delta:+.3f} nats <= 2 on some fold")
        if not self.ece_no_regression:
            bits.append("class-wise ECE regressed under DS")
        return "; ".join(bits) if bits else "all gates passed"


def ess_vs_ds_gate(
    n_cal: int,
    per_cell_min_count: int,
    fold_ll_deltas: list[float],  # DS - ESS per fold
    ece_deltas: dict[str, float],  # per label, DS - ESS (positive == worse)
    *,
    min_n_cal: int = 5000,  # §B.7
    min_cell_count: int = 20,  # §B.7
    min_ll_delta_per_fold: float = 2.0,  # §B.7
) -> DsEssGateEvaluation:
    """Decide whether to promote DS over ESS-scaling.

    Returns a `DsEssGateEvaluation` with a human-readable `reason`. This
    is a decision tool for the calibration pipeline; the production
    aggregator selects `ess` vs `dawid_skene` based on a flag.
    """
    n_cal_ok = n_cal >= min_n_cal and per_cell_min_count >= min_cell_count
    ll_gate_passed = bool(fold_ll_deltas) and all(
        delta > min_ll_delta_per_fold for delta in fold_ll_deltas
    )
    mean_ll_delta = float(np.mean(fold_ll_deltas)) if fold_ll_deltas else 0.0
    # Non-regression in class-wise ECE: no label may be worse under DS.
    ece_no_regression = all(delta <= 0.0 + 1e-6 for delta in ece_deltas.values())
    promote = n_cal_ok and ll_gate_passed and ece_no_regression
    return DsEssGateEvaluation(
        n_cal_ok=n_cal_ok,
        held_out_ll_delta=mean_ll_delta,
        ll_gate_passed=ll_gate_passed,
        ece_no_regression=ece_no_regression,
        promote_ds=promote,
    )
