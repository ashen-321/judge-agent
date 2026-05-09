"""Runtime canary + drift monitoring (design §A.7 / deploy §OPERATIONS).

Canary loop + drift detection. Triggers that each fire a recalibration
scheduling event:

    1. >= 10% input-embedding distribution shift (Mahalanobis, rolling).
    2. 90 days since last fit.
    3. Running-canary debiased-ECE drift > 0.02 absolute.
    4. Canary agreement-invariant failure rate > 5%.
    5. N_eff on active channels < 2 in > 2% of recent traffic.
    6. Shadow ACI empirical coverage drift > 2pp for 7 consecutive days
       (=> switch production to ACI quantile + trigger recalibration,
       per deploy §CORE BEHAVIORS 4).

This module is pure policy: :func:`check_triggers` consumes observable
metrics and returns a :class:`TriggerReport`. The scheduling side-effect
(queueing a calibration job, alerting on-call) is the caller's concern.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Sequence

import numpy as np
import structlog

_LOGGER = structlog.get_logger(__name__)


class TriggerReason(str, Enum):
    EMBEDDING_DRIFT = "embedding_drift"
    STALE_FIT = "stale_fit"
    ECE_DRIFT = "ece_drift"
    AGREEMENT_INVARIANT_FAILURE = "agreement_invariant_failure"
    N_EFF_FLOOR_BREACHED = "n_eff_floor_breached"
    SHADOW_ACI_DRIFT = "shadow_aci_drift"


@dataclass
class MonitorConfig:
    """Thresholds from design §A.7; overridable per tenant."""

    embedding_drift_threshold: float = 0.10  # 10% of items > Mahalanobis OOD threshold
    stale_fit_days: int = 90
    ece_drift_threshold: float = 0.02
    agreement_invariant_failure_rate: float = 0.05
    n_eff_low_traffic_fraction: float = 0.02
    n_eff_floor: float = 2.0
    aci_drift_threshold_pp: float = 0.02  # 2 pp from nominal
    aci_drift_consecutive_days: int = 7


@dataclass
class TriggerReport:
    """Aggregated output of :func:`check_triggers`."""

    should_recalibrate: bool
    should_switch_to_aci: bool
    triggers: list[TriggerReason] = field(default_factory=list)
    details: dict[str, float] = field(default_factory=dict)


@dataclass
class MonitorInputs:
    """Observable metrics fed into :func:`check_triggers`."""

    last_fit_at: datetime
    now: datetime
    # Embedding drift: fraction of recent items beyond Mahalanobis OOD threshold.
    mahalanobis_ood_fraction: float
    # Canary debiased-ECE drift from calibration baseline.
    canary_ece_debiased: float
    calibration_ece_debiased: float
    # Canary agreement-invariant failure rate.
    agreement_invariant_failure_rate: float
    # Fraction of recent traffic with N_eff < floor on the active channel set.
    n_eff_below_floor_fraction: float
    # Daily ACI empirical-coverage deltas from nominal (most-recent 14 days).
    aci_coverage_deltas_pp: Sequence[float]
    # Nominal coverage (1 - alpha), e.g. 0.90.
    nominal_coverage: float = 0.90


def check_triggers(
    inputs: MonitorInputs,
    config: MonitorConfig = MonitorConfig(),
) -> TriggerReport:
    """Apply every §A.7 rule and aggregate."""
    triggers: list[TriggerReason] = []
    details: dict[str, float] = {}

    # 1. Input embedding distribution shift
    if inputs.mahalanobis_ood_fraction >= config.embedding_drift_threshold:
        triggers.append(TriggerReason.EMBEDDING_DRIFT)
    details["mahalanobis_ood_fraction"] = float(inputs.mahalanobis_ood_fraction)

    # 2. Stale fit
    if (inputs.now - inputs.last_fit_at) >= timedelta(days=config.stale_fit_days):
        triggers.append(TriggerReason.STALE_FIT)
    details["days_since_last_fit"] = float(
        (inputs.now - inputs.last_fit_at).total_seconds() / 86400.0
    )

    # 3. ECE drift
    drift = abs(inputs.canary_ece_debiased - inputs.calibration_ece_debiased)
    details["ece_drift"] = float(drift)
    if drift > config.ece_drift_threshold:
        triggers.append(TriggerReason.ECE_DRIFT)

    # 4. Agreement-invariant failure rate
    details["agreement_invariant_failure_rate"] = float(
        inputs.agreement_invariant_failure_rate
    )
    if (
        inputs.agreement_invariant_failure_rate
        > config.agreement_invariant_failure_rate
    ):
        triggers.append(TriggerReason.AGREEMENT_INVARIANT_FAILURE)

    # 5. N_eff below floor in > 2% of recent traffic
    details["n_eff_below_floor_fraction"] = float(inputs.n_eff_below_floor_fraction)
    if inputs.n_eff_below_floor_fraction > config.n_eff_low_traffic_fraction:
        triggers.append(TriggerReason.N_EFF_FLOOR_BREACHED)

    # 6. Shadow ACI drift > 2pp for N consecutive days
    should_switch_to_aci = False
    deltas = list(inputs.aci_coverage_deltas_pp)
    details["aci_consecutive_breach_days"] = 0.0
    if deltas:
        run = 0
        max_run = 0
        for d in deltas:
            if abs(d) > config.aci_drift_threshold_pp:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        details["aci_consecutive_breach_days"] = float(max_run)
        if max_run >= config.aci_drift_consecutive_days:
            triggers.append(TriggerReason.SHADOW_ACI_DRIFT)
            should_switch_to_aci = True

    if triggers:
        _LOGGER.info(
            "monitor.triggers", triggers=[t.value for t in triggers], **details
        )

    return TriggerReport(
        should_recalibrate=bool(triggers),
        should_switch_to_aci=should_switch_to_aci,
        triggers=triggers,
        details=details,
    )


# --- Mahalanobis helper (§A.7 rule 1) -------------------------------------


def mahalanobis_ood_fraction(
    embeddings: np.ndarray,
    centroid: np.ndarray,
    precision: np.ndarray,
    threshold: float,
) -> float:
    """Fraction of items whose Mahalanobis distance exceeds ``threshold``.

    d(x) = sqrt((x - mu)^T Sigma^{-1} (x - mu)). ``precision`` is
    Sigma^{-1}; typically fit on the calibration embeddings and pinned
    to the artifact.
    """
    X = np.asarray(embeddings, dtype=np.float64)
    mu = np.asarray(centroid, dtype=np.float64)
    P = np.asarray(precision, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"embeddings must be 2D; got {X.shape}.")
    diff = X - mu  # (n, d)
    # Squared Mahalanobis distance, stable version.
    sqd = np.einsum("ni,ij,nj->n", diff, P, diff)
    sqd = np.clip(sqd, 0.0, None)
    d = np.sqrt(sqd)
    return float((d > threshold).mean()) if len(d) else 0.0
