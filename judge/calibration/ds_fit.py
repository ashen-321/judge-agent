"""Dawid-Skene fit decision + thin wrapper (design §B.7, §2.4).

Pure Dawid-Skene vs. ESS-scaling is a CALIBRATION-TIME decision; this
module owns the transition rule:

  Promote DS over ESS-scaling only when ALL THREE hold
  (§B.7, rechecked at every recalibration event):

    1. N_cal >= 5_000 AND per-(i, h, l) cell count >= 20 after
       discretization.
    2. Held-out per-item log-likelihood of DS beats ESS by > 2 nats
       averaged over 5-fold CV.
    3. Class-wise debiased ECE under DS is no worse than under ESS
       on EVERY label class.

If any check fails, stay on ESS-scaling. The active choice is recorded
as ``aggregator_kind`` on the :class:`CalibrationArtifact` manifest.

This module is a THIN wrapper: the heavy lifting (EM updates, confusion
matrix estimates, identifiability ordering) lives in
``judge/aggregator/dawid_skene.py`` which is owned by Cluster C. The
wrapper does import lazily so a missing aggregator module does not
break imports at test time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import structlog

_LOGGER = structlog.get_logger(__name__)


@dataclass(frozen=True)
class DSGateReport:
    """Outcome of the §B.7 transition test."""

    promoted: bool
    n_cal_ok: bool
    cell_count_ok: bool
    held_out_ll_gap_nats: float
    held_out_ok: bool
    per_class_ece_ok: bool
    per_class_ece_details: dict[int, dict[str, float]]
    reason: str


def check_transition_gates(
    n_cal: int,
    min_cell_count: int,
    held_out_ll_ess_per_item: float,
    held_out_ll_ds_per_item: float,
    per_class_ece_ess: dict[int, float],
    per_class_ece_ds: dict[int, float],
    *,
    n_cal_min: int = 5000,
    cell_count_min: int = 20,
    nat_gap_min: float = 2.0,
) -> DSGateReport:
    """Run all three gates from §B.7 and produce a structured decision.

    Parameters
    ----------
    n_cal:
        Calibration set size.
    min_cell_count:
        Minimum observed count across all per-(i, h, l) cells after DS
        fitting. < cell_count_min -> gate 1 fails.
    held_out_ll_ess_per_item:
    held_out_ll_ds_per_item:
        Per-item log-likelihoods of each aggregator, averaged over 5-fold
        CV. The DS gap is ``ll_ds - ll_ess``; must exceed ``nat_gap_min``.
    per_class_ece_ess, per_class_ece_ds:
        Class-wise debiased ECE keyed by label integer (0..L-1).

    Returns
    -------
    DSGateReport
        ``promoted=True`` iff all three gates pass.
    """
    n_cal_ok = n_cal >= n_cal_min
    cell_count_ok = min_cell_count >= cell_count_min
    ll_gap = held_out_ll_ds_per_item - held_out_ll_ess_per_item
    held_out_ok = ll_gap > nat_gap_min

    # Per-class ECE: DS must be no WORSE (i.e. ECE_ds <= ECE_ess) for every class.
    all_labels = set(per_class_ece_ess) | set(per_class_ece_ds)
    details: dict[int, dict[str, float]] = {}
    all_pass = True
    for lbl in sorted(all_labels):
        ess_v = per_class_ece_ess.get(lbl, float("inf"))
        ds_v = per_class_ece_ds.get(lbl, float("inf"))
        details[int(lbl)] = {"ess": float(ess_v), "ds": float(ds_v)}
        if ds_v > ess_v + 1e-9:
            all_pass = False

    promoted = n_cal_ok and cell_count_ok and held_out_ok and all_pass
    reason_parts: list[str] = []
    if not n_cal_ok:
        reason_parts.append(f"n_cal={n_cal} < {n_cal_min}")
    if not cell_count_ok:
        reason_parts.append(
            f"min_cell_count={min_cell_count} < {cell_count_min}"
        )
    if not held_out_ok:
        reason_parts.append(
            f"held_out_ll_gap={ll_gap:.3f} <= {nat_gap_min} nats"
        )
    if not all_pass:
        reason_parts.append("per_class_ece regression on >=1 class")
    reason = "; ".join(reason_parts) if reason_parts else "all gates passed"

    report = DSGateReport(
        promoted=promoted,
        n_cal_ok=n_cal_ok,
        cell_count_ok=cell_count_ok,
        held_out_ll_gap_nats=ll_gap,
        held_out_ok=held_out_ok,
        per_class_ece_ok=all_pass,
        per_class_ece_details=details,
        reason=reason,
    )
    _LOGGER.info(
        "ds_fit.transition_gates",
        promoted=promoted,
        reason=reason,
        ll_gap=ll_gap,
    )
    return report


def fit_dawid_skene(
    channel_outputs: np.ndarray,
    truth_labels: np.ndarray,
    *,
    n_regimes: int = 3,
    n_restarts: int = 10,
    tol: float = 1e-4,
    max_iters: int = 200,
    discretization_edges: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit the Simpson-2013 DS variant by supervised EM (design §B).

    Delegates to ``judge.aggregator.dawid_skene.DawidSkene.fit``. Imported
    lazily so tests that never trip DS do not require the aggregator
    module to exist on disk.

    Parameters
    ----------
    channel_outputs:
        Shape ``(N_cal, k)`` of discrete channel verdicts in
        ``{0,..,|E_i|-1}``.
    truth_labels:
        Shape ``(N_cal,)`` of known ground-truth ``H^{(n)} in {0, 1}``.
    n_regimes:
        L in §B.1; default 3, search cap is min(5, k-1).

    Returns
    -------
    dict
        Serializable state dict produced by the aggregator; stored in
        :attr:`CalibrationArtifact.dawid_skene_state`.
    """
    try:
        from judge.aggregator.dawid_skene import DawidSkene  # local import
    except ImportError as exc:  # pragma: no cover -- cluster C ordering
        raise RuntimeError(
            "fit_dawid_skene: judge.aggregator.dawid_skene not yet available. "
            "This thin wrapper delegates the real EM; ensure Cluster C has "
            "landed before enabling DS."
        ) from exc

    ds = DawidSkene(
        n_regimes=n_regimes,
        n_restarts=n_restarts,
        tol=tol,
        max_iters=max_iters,
        discretization_edges=discretization_edges,
    )
    ds.fit(channel_outputs, truth_labels)
    return ds.state_dict()
