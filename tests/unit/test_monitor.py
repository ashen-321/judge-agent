"""Tests for judge.calibration.monitor (recalibration triggers per §A.7)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from judge.calibration.monitor import (
    MonitorConfig,
    MonitorInputs,
    TriggerReason,
    check_triggers,
    mahalanobis_ood_fraction,
)


pytestmark = pytest.mark.unit


def _baseline_inputs() -> MonitorInputs:
    now = datetime(2026, 5, 9, tzinfo=timezone.utc)
    return MonitorInputs(
        last_fit_at=now - timedelta(days=1),
        now=now,
        mahalanobis_ood_fraction=0.0,
        canary_ece_debiased=0.03,
        calibration_ece_debiased=0.03,
        agreement_invariant_failure_rate=0.0,
        n_eff_below_floor_fraction=0.0,
        aci_coverage_deltas_pp=[0.0] * 14,
    )


def test_no_triggers_baseline():
    r = check_triggers(_baseline_inputs())
    assert not r.should_recalibrate
    assert not r.should_switch_to_aci
    assert r.triggers == []


def test_trigger_embedding_drift():
    inp = _baseline_inputs()
    inp.mahalanobis_ood_fraction = 0.15  # > 10%
    r = check_triggers(inp)
    assert r.should_recalibrate
    assert TriggerReason.EMBEDDING_DRIFT in r.triggers


def test_trigger_stale_fit():
    inp = _baseline_inputs()
    inp.last_fit_at = inp.now - timedelta(days=91)
    r = check_triggers(inp)
    assert r.should_recalibrate
    assert TriggerReason.STALE_FIT in r.triggers


def test_trigger_ece_drift():
    inp = _baseline_inputs()
    inp.canary_ece_debiased = 0.10  # +0.07 vs cal 0.03 > 0.02
    r = check_triggers(inp)
    assert r.should_recalibrate
    assert TriggerReason.ECE_DRIFT in r.triggers


def test_trigger_agreement_invariant():
    inp = _baseline_inputs()
    inp.agreement_invariant_failure_rate = 0.07  # > 5%
    r = check_triggers(inp)
    assert r.should_recalibrate
    assert TriggerReason.AGREEMENT_INVARIANT_FAILURE in r.triggers


def test_trigger_n_eff_below_floor():
    inp = _baseline_inputs()
    inp.n_eff_below_floor_fraction = 0.05  # > 2%
    r = check_triggers(inp)
    assert r.should_recalibrate
    assert TriggerReason.N_EFF_FLOOR_BREACHED in r.triggers


def test_shadow_aci_switch_after_seven_consecutive_days():
    """ACI coverage drift > 2pp for >= 7 consecutive days triggers switch-to-ACI."""
    inp = _baseline_inputs()
    inp.aci_coverage_deltas_pp = [0.03] * 7 + [0.0] * 7
    r = check_triggers(inp)
    assert r.should_switch_to_aci
    assert TriggerReason.SHADOW_ACI_DRIFT in r.triggers


def test_shadow_aci_below_threshold_does_not_switch():
    inp = _baseline_inputs()
    inp.aci_coverage_deltas_pp = [0.01] * 14  # below 2pp threshold
    r = check_triggers(inp)
    assert not r.should_switch_to_aci
    assert TriggerReason.SHADOW_ACI_DRIFT not in r.triggers


def test_shadow_aci_short_breach_does_not_switch():
    inp = _baseline_inputs()
    inp.aci_coverage_deltas_pp = [0.03] * 3 + [0.0] * 11  # only 3 consecutive
    r = check_triggers(inp)
    assert not r.should_switch_to_aci


def test_multiple_triggers_aggregate():
    inp = _baseline_inputs()
    inp.mahalanobis_ood_fraction = 0.20
    inp.last_fit_at = inp.now - timedelta(days=100)
    r = check_triggers(inp)
    assert r.should_recalibrate
    assert {TriggerReason.EMBEDDING_DRIFT, TriggerReason.STALE_FIT}.issubset(
        set(r.triggers)
    )


def test_mahalanobis_helper_rejects_non_2d():
    with pytest.raises(ValueError):
        mahalanobis_ood_fraction(
            np.array([1.0, 2.0]),
            np.array([0.0, 0.0]),
            np.eye(2),
            0.5,
        )


def test_mahalanobis_recovers_identity():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    mu = np.zeros(2)
    P = np.eye(2)
    f = mahalanobis_ood_fraction(X, mu, P, threshold=1.5)
    # distances are 0, 1, 2; only the third > 1.5
    assert f == pytest.approx(1 / 3, abs=1e-9)


def test_mahalanobis_zero_samples_fraction_zero():
    f = mahalanobis_ood_fraction(np.zeros((0, 3)), np.zeros(3), np.eye(3), 0.5)
    assert f == 0.0
