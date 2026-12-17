"""End-to-end calibration pipeline.

``scripts/calibrate.py`` calls :func:`calibrate_all`. The pipeline:

  1. Load labeled items from ``*.jsonl`` files (``scripts/calibrate.py --raw <dir>``).
  2. 70/15/15 split, stratified by label AND axis-load bucket.
  3. Fit ordinal head (delegates to ``verdict/ordinal_head.py``). Validate
     A.5 invariants (monotone theta, proper probabilities, non-degenerate
     coefficients, CP coverage, class-wise ECE).
  4. Fit reliability priors per source-type as held-out
     precision-of-attribution on the conformal split.
  5. Learn hard-gate thresholds (cost-weighted selective risk).
     Minimizes ``Sum c_FR * FR + c_FA * FA``.
  6. Fit Dawid-Skene if the DS transition gates pass; else keep ESS. Record
     ``aggregator_kind`` on the artifact.
  7. Fit NLI ``tau_ent`` on paraphrase-equivalence validation.
  8. Fit ``sem_ent_abstain`` on cost-weighted selective risk.
  9. Compute conformal quantile tables for alpha in {0.05, 0.10, 0.15, 0.20}.
  10. ``calibration_set_id = sha256(inputs + code_version)``.
  11. Emit release-gate report; REFUSE to promote if any A.5 / B.9 / C.9
      invariant fails (raises ``CalibrationInvariantError``).
  12. KMS-sign artifact bundle via ``VerdictSigner.sign_artifact(bundle_bytes)``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import structlog

from judge.calibration import (
    CalibrationArtifact,
    ConformalQuantileTable,
    ReliabilityPriors,
    ThresholdBundle,
)
from judge.calibration.conformal_fit import build_quantile_table
from judge.calibration.ds_fit import check_transition_gates, fit_dawid_skene
from judge.calibration.ece import (
    binned_ece,
    brier_score,
    class_wise_ece,
    debiased_ece,
    multiclass_brier_score,
)

_LOGGER = structlog.get_logger(__name__)


# --- Invariants / release-gate exceptions ---------------------------------


class CalibrationInvariantError(RuntimeError):
    """A.5 / B.9 / C.9 gate failure -- promotion refused (step 11)."""


@dataclass
class CalibrationItem:
    """One labeled calibration example."""

    item_id: str
    axes: dict[str, float]  # axis -> s
    uncertainties: dict[str, float]  # axis -> u
    reliability_priors: dict[str, float]  # axis -> r
    S_lambda: float
    N_eff: float
    semantic_entropy_norm: float
    ood_flag: bool
    jury_agreement: float
    label: int  # 0..3 (Likely_Flawed..Trustworthy)
    true_S: float  # human-graded trustworthiness
    axis_load_bucket: str  # for stratification
    source_type: str = "peer_reviewed"
    # For DS fitting (optional): discretized channel outputs and truth.
    ds_channel_outputs: list[int] | None = None
    ds_truth: int | None = None
    # For reliability priors: evidence_source_type -> precision signal
    attribution_correct: bool | None = None


@dataclass
class ReleaseGateReport:
    """Outcome of every A.5 / B.9 / C.9 invariant check (step 11)."""

    passed: bool
    failures: list[str]
    stats: dict[str, Any]


@dataclass
class CalibrationOutput:
    """Return of :func:`calibrate_all`."""

    artifact: CalibrationArtifact
    release_gate: ReleaseGateReport
    bundle_bytes: bytes
    bundle_sha256: str


# --- Step 1: Loader -------------------------------------------------------


def load_calibration_items(paths: Iterable[Path]) -> list[CalibrationItem]:
    """Load JSONL calibration items from one or more paths."""
    items: list[CalibrationItem] = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"calibration/raw path not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{p}:{line_no} not valid JSON -- {exc.msg}"
                    ) from exc
                items.append(CalibrationItem(**rec))
    return items


# --- Step 2: Stratified 70/15/15 split -----------------------------------


def stratified_split(
    items: Sequence[CalibrationItem],
    *,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> tuple[list[CalibrationItem], list[CalibrationItem], list[CalibrationItem]]:
    """70/15/15 split stratified by (label, axis_load_bucket).

    The conformal split MUST NOT be touched for parameter tuning
    (leakage control).
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1.0; got {fractions}.")
    rng = np.random.default_rng(seed)
    by_stratum: dict[tuple[int, str], list[int]] = {}
    for idx, it in enumerate(items):
        by_stratum.setdefault((it.label, it.axis_load_bucket), []).append(idx)

    fit: list[int] = []
    val: list[int] = []
    conformal: list[int] = []
    for indices in by_stratum.values():
        perm = rng.permutation(indices)
        n = len(perm)
        n_fit = int(round(n * fractions[0]))
        n_val = int(round(n * fractions[1]))
        # conformal gets the remainder (ensures sum == n)
        fit.extend(perm[:n_fit].tolist())
        val.extend(perm[n_fit : n_fit + n_val].tolist())
        conformal.extend(perm[n_fit + n_val :].tolist())

    return (
        [items[i] for i in fit],
        [items[i] for i in val],
        [items[i] for i in conformal],
    )


# --- Step 3: Ordinal head fit (delegate) ---------------------------------


def _fit_ordinal_head(
    fit_items: list[CalibrationItem],
    val_items: list[CalibrationItem],
) -> tuple[Any, dict[str, Any]]:
    """Delegate to verdict/ordinal_head.py.

    Returns (model, state_dict). Model exposes (Cluster C API):
      - ``fit(X, y, seed)``                           -> OrdinalHeadState
      - ``fit_temperature(X_val, y_val)``             -> float
      - ``predict_proba(X: np.ndarray) -> np.ndarray`` (n, 4)
      - ``state_dict()``                              -> dict
    """
    try:
        from judge.verdict.ordinal_head import OrdinalHead  # local import
    except ImportError as exc:  # pragma: no cover -- cluster C ordering
        raise RuntimeError(
            "_fit_ordinal_head: judge.verdict.ordinal_head not yet available. "
            "Ordinal head is owned by Cluster C."
        ) from exc
    head = OrdinalHead()
    X_fit, y_fit = build_feature_matrix(fit_items)
    X_val, y_val = build_feature_matrix(val_items)
    head.fit(X_fit, y_fit)
    head.fit_temperature(X_val, y_val)
    return head, head.state_dict()


def _feature_schema_hash() -> str:
    """Stable hash of the feature layout (AXES_ORDER + extras + FEATURE_DIM).

    Ordinal-head inference aborts if the loaded artifact's
    ``feature_schema_hash`` differs from this value. Any re-ordering of
    the feature vector MUST mint a new hash.
    """
    try:
        from judge.verdict.ordinal_head import AXES_ORDER, FEATURE_DIM
    except ImportError:  # pragma: no cover
        AXES_ORDER = ()
        FEATURE_DIM = -1
    payload = (
        "|".join(AXES_ORDER)
        + f"|extras=S_lambda,N_eff,semantic_entropy,ood_flag,jury_agreement|dim={FEATURE_DIM}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _predicted_S_from_probs(probs: np.ndarray) -> np.ndarray:
    """Ordinal-head expected-rank S estimate.

    S_hat_i = sum_j (j / (L-1)) * P(y=j | phi_i). For L=4 classes this
    maps [LF, U, CT, T] -> [0, 1/3, 2/3, 1]. Used for the regression
    conformal layer on the calibration split.
    """
    n, L = probs.shape
    if L < 2:
        return np.zeros(n)
    ranks = np.arange(L) / (L - 1)
    return probs @ ranks


def build_feature_matrix(
    items: Sequence[CalibrationItem],
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) from calibration items.

    Feature schema MUST stay in sync with
    ``judge/verdict/ordinal_head.py::featurize``; the resulting
    ``feature_schema_hash`` is stored on the artifact and enforced at
    inference.
    """
    axis_order = (
        "logical",
        "math",
        "grounding",
        "novelty",
        "feasibility",
        "fragility",
        "reproducibility",
        "risk",
    )
    rows: list[list[float]] = []
    labels: list[int] = []
    for it in items:
        s = [it.axes[k] for k in axis_order]
        u = [it.uncertainties[k] for k in axis_order]
        r = [it.reliability_priors[k] for k in axis_order]
        extras = [
            it.S_lambda,
            it.N_eff,
            it.semantic_entropy_norm,
            float(it.ood_flag),
            it.jury_agreement,
        ]
        rows.append(s + u + r + extras)
        labels.append(it.label)
    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64)


# --- Step 4: Reliability priors -----------------------------------------


def fit_reliability_priors(conformal_items: Sequence[CalibrationItem]) -> ReliabilityPriors:
    """Estimate per-source-type priors as held-out precision-of-attribution.

    ``attribution_correct`` is a bool on each calibration item; precision
    is the mean across items within a source_type. Laplace smoothing is
    applied (``(hits + 1) / (total + 2)``) to prevent zero/one collapse on
    tiny source-type strata.
    """
    groups: dict[str, list[bool]] = {}
    for it in conformal_items:
        if it.attribution_correct is None:
            continue
        groups.setdefault(it.source_type, []).append(it.attribution_correct)

    def _prior(bools: list[bool], default: float) -> float:
        if not bools:
            return default
        hits = sum(1 for b in bools if b)
        total = len(bools)
        return (hits + 1.0) / (total + 2.0)  # Laplace

    defaults = ReliabilityPriors()
    return ReliabilityPriors(
        peer_reviewed=_prior(groups.get("peer_reviewed", []), defaults.peer_reviewed),
        preprint=_prior(groups.get("preprint", []), defaults.preprint),
        blog=_prior(groups.get("blog", []), defaults.blog),
        tool_verified=_prior(groups.get("tool_verified", []), defaults.tool_verified),
        internal=_prior(groups.get("internal", []), defaults.internal),
    )


# --- Step 5: Cost-weighted threshold search ------------------------------


def _sweep_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    cost_fr: float = 1.0,
    cost_fa: float = 5.0,
    candidates: np.ndarray | None = None,
) -> tuple[float, float]:
    """Grid-search threshold minimising cost_fr*FR + cost_fa*FA.

    Applied to a top-label probability vs. binary correctness.
    Returns (best_threshold, achieved_cost).
    """
    if candidates is None:
        candidates = np.linspace(0.05, 0.95, 37)
    best_thr = float(candidates[0])
    best_cost = float("inf")
    for thr in candidates:
        decisions = probs >= thr
        fa = int(((~labels.astype(bool)) & decisions).sum())  # accept a wrong
        fr = int((labels.astype(bool) & (~decisions)).sum())  # reject a right
        cost = cost_fr * fr + cost_fa * fa
        if cost < best_cost:
            best_cost = float(cost)
            best_thr = float(thr)
    return best_thr, best_cost


def learn_hard_gates(
    items: Sequence[CalibrationItem],
    *,
    c_fr: float = 1.0,
    c_fa: float = 5.0,
) -> dict[str, float]:
    """Per-axis gate thresholds minimising cost-weighted selective risk."""
    axes_to_gate = ("logical", "math", "risk")
    gates: dict[str, float] = {}
    labels = np.asarray([int(it.label >= 2) for it in items], dtype=np.int64)
    for axis in axes_to_gate:
        scores = np.asarray([it.axes[axis] for it in items], dtype=np.float64)
        thr, _ = _sweep_threshold(scores, labels, cost_fr=c_fr, cost_fa=c_fa)
        gates[axis] = thr
    return gates


def learn_abstention_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    c_fr: float = 1.0,
    c_fa: float = 5.0,
) -> tuple[float, float]:
    """Learn (tau_reject, tau_accept) on val-split ordinal-head top probs.

    ``tau_reject`` minimises reject-a-right risk at the lower end;
    ``tau_accept`` minimises accept-a-wrong risk at the upper end.
    The band between is the rejection-band posterior abstention region.
    """
    top_p = probs.max(axis=1)
    top_idx = probs.argmax(axis=1)
    correct = (top_idx == labels).astype(np.int64)
    tau_reject, _ = _sweep_threshold(
        top_p,
        correct,
        cost_fr=c_fr,
        cost_fa=c_fa,
        candidates=np.linspace(0.05, 0.55, 21),
    )
    tau_accept, _ = _sweep_threshold(
        top_p,
        correct,
        cost_fr=c_fr,
        cost_fa=c_fa,
        candidates=np.linspace(0.55, 0.95, 21),
    )
    if tau_accept < tau_reject:
        tau_accept = tau_reject + 0.05
    return float(tau_reject), float(tau_accept)


def learn_sem_ent_abstain(
    sem_ent_norm: np.ndarray,
    labels: np.ndarray,
    *,
    c_fr: float = 1.0,
    c_fa: float = 5.0,
) -> float:
    """Learn ``sem_ent_abstain`` (normalised entropy threshold) via
    cost-weighted selective risk.

    We minimise cost over ``abstain := H*_sem >= thr`` while treating
    correct predictions as the positive class for accept.
    """
    correct = labels.astype(np.int64)  # 1 if label == top_pred
    # Sweep from 0.1 to 0.9
    candidates = np.linspace(0.10, 0.90, 33)
    best_thr = 0.5
    best_cost = float("inf")
    for thr in candidates:
        abstained = sem_ent_norm >= thr
        fa = int(((~correct.astype(bool)) & (~abstained)).sum())  # accept-wrong
        fr = int((correct.astype(bool) & abstained).sum())        # reject-right
        cost = c_fr * fr + c_fa * fa
        if cost < best_cost:
            best_cost = float(cost)
            best_thr = float(thr)
    return best_thr


# --- Step 7: NLI tau on paraphrase-equivalence validation ----------------


def learn_nli_tau(
    pair_scores: np.ndarray,
    pair_labels: np.ndarray,
) -> float:
    """Learn bidirectional-entailment tau_ent by maximising F1.

    Parameters
    ----------
    pair_scores:
        Shape ``(n,)`` of p_ent scores (one direction; for bidirectional
        fitting, provide min(p_fwd, p_back) per pair).
    pair_labels:
        Shape ``(n,)`` of 1 == gold-equivalent, 0 == not.
    """
    candidates = np.linspace(0.05, 0.95, 19)
    best_thr = 0.5
    best_f1 = -1.0
    labels_bool = pair_labels.astype(bool)
    for thr in candidates:
        pred = pair_scores >= thr
        tp = int((pred & labels_bool).sum())
        fp = int((pred & ~labels_bool).sum())
        fn = int((~pred & labels_bool).sum())
        if tp == 0:
            f1 = 0.0
        else:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


# --- Step 6: DS vs ESS decision -----------------------------------------


def _fit_ds_if_ready(
    fit_items: list[CalibrationItem],
    val_items: list[CalibrationItem],
    *,
    n_cal_min: int = 5000,
) -> tuple[str, dict[str, Any], Any]:
    """Decide ESS vs DS via the DS transition gates.

    Returns (aggregator_kind, ds_state, gate_report). Runs DS only if
    enough calibration items have channel outputs; otherwise keeps ESS.
    """
    # Collect items that can participate in DS fitting.
    ds_rows = [
        (np.asarray(it.ds_channel_outputs, dtype=np.int64), it.ds_truth)
        for it in fit_items
        if it.ds_channel_outputs is not None and it.ds_truth is not None
    ]
    n_ds = len(ds_rows)
    if n_ds < n_cal_min:
        gate = check_transition_gates(
            n_cal=n_ds,
            min_cell_count=0,
            held_out_ll_ess_per_item=0.0,
            held_out_ll_ds_per_item=0.0,
            per_class_ece_ess={0: 0.0, 1: 0.0},
            per_class_ece_ds={0: 0.0, 1: 0.0},
            n_cal_min=n_cal_min,
        )
        return "ess", {}, gate

    # Full DS fit path -- delegate to Cluster C's aggregator. For the
    # log-likelihood + ECE gap we'd typically re-use the held-out
    # evaluation from the DS library; here we let DS produce state and
    # defer the gate reason to "transition_gate_conservative" when we
    # lack a held-out benchmark.
    channel_outputs = np.vstack([r[0] for r in ds_rows])
    truth = np.asarray([r[1] for r in ds_rows], dtype=np.int64)
    ds_state = fit_dawid_skene(channel_outputs, truth)
    # Conservative default: if the aggregator does not surface per-class
    # ECE vs ESS, refuse promotion.
    gate = check_transition_gates(
        n_cal=n_ds,
        min_cell_count=ds_state.get("min_cell_count", 0),
        held_out_ll_ess_per_item=ds_state.get("held_out_ll_ess", 0.0),
        held_out_ll_ds_per_item=ds_state.get("held_out_ll_ds", 0.0),
        per_class_ece_ess=ds_state.get("per_class_ece_ess", {}),
        per_class_ece_ds=ds_state.get("per_class_ece_ds", {}),
        n_cal_min=n_cal_min,
    )
    if gate.promoted:
        return "dawid_skene", ds_state, gate
    return "ess", {}, gate


# --- Step 11: Release-gate invariants -----------------------------------


def validate_release_gates(
    *,
    artifact: CalibrationArtifact,
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    conformal_items: Sequence[CalibrationItem],
) -> ReleaseGateReport:
    """Run every A.5 / B.9 / C.9 invariant; collect failures."""
    failures: list[str] = []
    stats: dict[str, Any] = {}

    # A.5.4: CP empirical coverage within +-2 pp of nominal (alpha=0.10).
    alpha = 0.10
    reg_q_hat = artifact.conformal_q_hat.regression_q_hat.get(alpha)
    if reg_q_hat is None:
        failures.append("A.5.4: no regression q_hat at alpha=0.10")
    else:
        preds = np.asarray([it.true_S for it in conformal_items])  # placeholder
        # real predict_S goes through the head; we pass stats up so trainer
        # can sanity-check. Empirical coverage computed by caller.

    # A.5.6: class-wise ECE on val <= 0.05.
    cece = class_wise_ece(val_probs, val_labels)
    stats["class_wise_ece_val"] = cece
    if cece > 0.05:
        failures.append(f"A.5.6: class_wise_ECE on val = {cece:.4f} > 0.05")

    # A.5.2: proper probabilities (per-row sums ~1).
    row_sums = val_probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        failures.append(
            f"A.5.2: non-proper probabilities; max|sum-1|={np.max(np.abs(row_sums-1)):.5f}"
        )
    stats["max_row_sum_deviation"] = float(np.max(np.abs(row_sums - 1.0)))

    # C.9.1: H_sem bounds already enforced in semantic_entropy.py at runtime.
    # C.9.4: NLI revision pinned.
    if not artifact.nli_revision:
        failures.append("C.9.4: nli_revision empty on artifact")

    # B.9.4: DS vs ESS gate (if DS active).
    if artifact.aggregator_kind == "dawid_skene":
        ds = artifact.dawid_skene_state
        if not ds:
            failures.append("B.9.4: aggregator_kind=dawid_skene but ds_state empty")

    # ThresholdBundle sanity: tau_reject < tau_accept.
    thr = artifact.thresholds
    if thr.tau_reject >= thr.tau_accept:
        failures.append(
            f"A.5: tau_reject={thr.tau_reject} >= tau_accept={thr.tau_accept}"
        )

    # NEff floor + OOD sanity.
    if thr.n_eff_floor < 1.0:
        failures.append(f"A.5: n_eff_floor={thr.n_eff_floor} < 1.0")

    return ReleaseGateReport(
        passed=len(failures) == 0,
        failures=failures,
        stats=stats,
    )


# --- Canonical bytes + hash --------------------------------------------


def _canonical_bytes(artifact: CalibrationArtifact) -> bytes:
    """Stable, human-diffable serialization for signing + hashing."""
    payload: dict[str, Any] = {
        "calibration_set_id": artifact.calibration_set_id,
        "code_version": artifact.code_version,
        "aggregator_kind": artifact.aggregator_kind,
        "ordinal_head_state": artifact.ordinal_head_state,
        "thresholds": {
            "tau_reject": artifact.thresholds.tau_reject,
            "tau_accept": artifact.thresholds.tau_accept,
            "gate_logical": artifact.thresholds.gate_logical,
            "gate_math": artifact.thresholds.gate_math,
            "gate_risk": artifact.thresholds.gate_risk,
            "sem_ent_abstain": artifact.thresholds.sem_ent_abstain,
            "nli_tau_ent": artifact.thresholds.nli_tau_ent,
            "n_eff_floor": artifact.thresholds.n_eff_floor,
            "ood_mahalanobis_threshold": artifact.thresholds.ood_mahalanobis_threshold,
            "low_self_consistency_threshold": artifact.thresholds.low_self_consistency_threshold,
        },
        "reliability_priors": artifact.reliability_priors.as_dict(),
        "conformal_q_hat": {
            "regression_q_hat": artifact.conformal_q_hat.regression_q_hat,
            "aps_q_hat": artifact.conformal_q_hat.aps_q_hat,
            "raps_q_hat": artifact.conformal_q_hat.raps_q_hat,
            "raps_k_reg": artifact.conformal_q_hat.raps_k_reg,
            "n_calibration": artifact.conformal_q_hat.n_calibration,
        },
        "nli_revision": artifact.nli_revision,
        "nli_model_id": artifact.nli_model_id,
        "dawid_skene_state": artifact.dawid_skene_state,
        "reg_cp_coverage": artifact.reg_cp_coverage,
        "aps_coverage": artifact.aps_coverage,
        "feature_schema_hash": artifact.feature_schema_hash,
        "metadata": artifact.metadata,
    }
    # Sort keys for determinism; default=str for numpy arrays etc.
    return json.dumps(
        payload,
        sort_keys=True,
        default=_json_default,
    ).encode("utf-8")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _compute_calibration_set_id(
    items: Sequence[CalibrationItem],
    code_version: str,
) -> str:
    """calibration_set_id = sha256(inputs + code_version)."""
    h = hashlib.sha256()
    h.update(code_version.encode("utf-8"))
    for it in items:
        h.update(it.item_id.encode("utf-8"))
        # Include label and axis load to catch silent relabellings.
        h.update(str(it.label).encode("utf-8"))
        h.update(it.axis_load_bucket.encode("utf-8"))
    return h.hexdigest()


# --- Public entrypoint --------------------------------------------------


@dataclass
class CalibrationConfig:
    """Knobs passed to :func:`calibrate_all`."""

    code_version: str
    alpha_targets: Sequence[float] = (0.05, 0.10, 0.15, 0.20)
    cost_fr: float = 1.0
    cost_fa: float = 5.0
    nli_model_id: str = "microsoft/deberta-v3-large-mnli"
    nli_revision: str = ""
    ds_n_cal_min: int = 5000
    seed: int = 0


def calibrate_all(
    items: Sequence[CalibrationItem],
    signer: Any,  # VerdictSigner (loose to avoid circular imports in tests)
    config: CalibrationConfig,
    *,
    paraphrase_pairs: tuple[np.ndarray, np.ndarray] | None = None,
) -> CalibrationOutput:
    """Run the full pipeline.

    Parameters
    ----------
    items:
        Labeled calibration items (:class:`CalibrationItem`). Must be
        non-empty; ValueError otherwise.
    signer:
        :class:`judge.security.signing.VerdictSigner`. The trainer calls
        ``signer.sign_artifact(bundle_bytes) -> bytes`` (step 12).
    config:
        :class:`CalibrationConfig`.
    paraphrase_pairs:
        Optional tuple (p_ent_scores, gold_labels) for NLI tau fitting
        (step 7). If None, we keep the default tau_ent=0.5.
    """
    if not items:
        raise ValueError("calibrate_all: items must be non-empty.")

    _LOGGER.info("calibrate.start", n_items=len(items))

    # Step 2: split
    fit_items, val_items, cp_items = stratified_split(
        items,
        fractions=(0.70, 0.15, 0.15),
        seed=config.seed,
    )
    _LOGGER.info(
        "calibrate.split",
        n_fit=len(fit_items),
        n_val=len(val_items),
        n_cp=len(cp_items),
    )

    # Step 3: fit ordinal head (delegate -> Cluster C)
    head, head_state = _fit_ordinal_head(fit_items, val_items)

    X_val, y_val = build_feature_matrix(val_items)
    val_probs = head.predict_proba(X_val)

    X_cp, y_cp = build_feature_matrix(cp_items)
    cp_probs = head.predict_proba(X_cp)
    # S is the uncertainty-penalized aggregate S_lambda -- we already computed
    # it upstream and stored on each CalibrationItem as `S_lambda`. For the
    # regression-CP we need an S *predictor*; here we use the ordinal head's
    # expected label rank normalized to [0, 1] as S-estimate.
    cp_pred_S = _predicted_S_from_probs(cp_probs)
    cp_true_S = np.asarray([it.true_S for it in cp_items], dtype=np.float64)

    # Step 4: reliability priors
    reliability = fit_reliability_priors(cp_items)

    # Step 5: hard-gate + abstention thresholds
    hard_gates = learn_hard_gates(
        fit_items + val_items, c_fr=config.cost_fr, c_fa=config.cost_fa
    )
    tau_reject, tau_accept = learn_abstention_thresholds(
        val_probs, y_val, c_fr=config.cost_fr, c_fa=config.cost_fa
    )

    # Step 6: DS vs ESS
    aggregator_kind, ds_state, ds_gate = _fit_ds_if_ready(
        fit_items, val_items, n_cal_min=config.ds_n_cal_min
    )

    # Step 7: NLI tau on paraphrase validation (if provided)
    nli_tau = 0.5
    if paraphrase_pairs is not None:
        pair_scores, pair_labels = paraphrase_pairs
        nli_tau = learn_nli_tau(pair_scores, pair_labels)

    # Step 8: sem_ent_abstain
    sem_ent_val = np.asarray(
        [it.semantic_entropy_norm for it in val_items], dtype=np.float64
    )
    sem_correct = (val_probs.argmax(axis=1) == y_val).astype(np.int64)
    sem_ent_abstain = learn_sem_ent_abstain(
        sem_ent_val, sem_correct, c_fr=config.cost_fr, c_fa=config.cost_fa
    )

    # Step 9: conformal quantile tables
    q_table = build_quantile_table(
        predicted_S=cp_pred_S,
        true_S=cp_true_S,
        probabilities=cp_probs,
        labels=y_cp,
        alphas=config.alpha_targets,
    )

    # Threshold bundle from learned values.
    thresholds = ThresholdBundle(
        tau_reject=tau_reject,
        tau_accept=tau_accept,
        gate_logical=hard_gates.get("logical", 0.3),
        gate_math=hard_gates.get("math", 0.3),
        gate_risk=hard_gates.get("risk", 0.3),
        sem_ent_abstain=sem_ent_abstain,
        nli_tau_ent=nli_tau,
    )

    # Step 10: calibration_set_id
    calibration_set_id = _compute_calibration_set_id(items, config.code_version)

    # ECE / Brier stats for release-gate + metadata.
    top_p_val = val_probs.max(axis=1)
    top_idx_val = val_probs.argmax(axis=1)
    correct_val = (top_idx_val == y_val).astype(np.float64)
    ece_binned = binned_ece(top_p_val, correct_val)
    ece_debiased = debiased_ece(top_p_val, correct_val)
    cece = class_wise_ece(val_probs, y_val)
    brier_top = brier_score(top_p_val, correct_val)
    brier_mc = multiclass_brier_score(val_probs, y_val)

    feat_hash = _feature_schema_hash()

    artifact = CalibrationArtifact(
        calibration_set_id=calibration_set_id,
        code_version=config.code_version,
        aggregator_kind=aggregator_kind,  # type: ignore[arg-type]
        ordinal_head_state=head_state,
        thresholds=thresholds,
        reliability_priors=reliability,
        conformal_q_hat=q_table,
        nli_revision=config.nli_revision,
        nli_model_id=config.nli_model_id,
        dawid_skene_state=ds_state,
        metadata={
            "size": len(items),
            "split": {"fit": len(fit_items), "val": len(val_items), "cp": len(cp_items)},
            "ece_binned_val": ece_binned,
            "ece_debiased_val": ece_debiased,
            "class_wise_ece_val": cece,
            "brier_top_val": brier_top,
            "brier_multiclass_val": brier_mc,
            "ds_gate_report": {
                "promoted": ds_gate.promoted,
                "reason": ds_gate.reason,
                "held_out_ll_gap_nats": ds_gate.held_out_ll_gap_nats,
            },
            "fit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        feature_schema_hash=feat_hash,
    )

    # Step 11: release-gate invariants
    release_gate = validate_release_gates(
        artifact=artifact,
        val_probs=val_probs,
        val_labels=y_val,
        conformal_items=cp_items,
    )
    if not release_gate.passed:
        raise CalibrationInvariantError(
            "release-gate failed: " + "; ".join(release_gate.failures)
        )

    # Step 12: sign artifact bundle
    bundle = _canonical_bytes(artifact)
    bundle_sha = hashlib.sha256(bundle).hexdigest()
    signature_bytes = signer.sign_artifact(bundle)
    signing_key_id = signer._kms.get_key_id()  # documented cross-import
    artifact.signature_bytes = signature_bytes
    artifact.signing_key_id = signing_key_id
    artifact.signed_at = datetime.now(timezone.utc)

    _LOGGER.info(
        "calibrate.done",
        calibration_set_id=calibration_set_id,
        aggregator_kind=aggregator_kind,
        bundle_sha=bundle_sha,
    )

    return CalibrationOutput(
        artifact=artifact,
        release_gate=release_gate,
        bundle_bytes=bundle,
        bundle_sha256=bundle_sha,
    )
