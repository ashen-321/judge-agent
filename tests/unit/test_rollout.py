"""Tests for judge.calibration.rollout (blue/green artifact swap)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from judge.calibration import CalibrationArtifact
from judge.calibration.rollout import (
    InvariantFailureError,
    RolloutConfig,
    SIGHUPReloader,
    SignatureMismatchError,
    canary_soak,
    pre_reload_validation,
    rollout,
    shadow_mode_coverage_check,
)


pytestmark = pytest.mark.unit


def _make_artifact(cid: str = "cal-unit-1") -> CalibrationArtifact:
    return CalibrationArtifact(
        calibration_set_id=cid,
        code_version="test-v",
        signature_bytes=b"sig-bytes",
        signing_key_id="mock-key-1",
    )


def _verifier_ok(_b: bytes, _s: bytes, _k: str) -> bool:
    return True


def _verifier_bad(_b: bytes, _s: bytes, _k: str) -> bool:
    return False


# --- pre_reload_validation ------------------------------------------------


def test_pre_reload_passes_when_signed_and_no_invariants():
    art = _make_artifact()
    r = pre_reload_validation(
        art, verify_signature=_verifier_ok, bundle_bytes=b"bundle"
    )
    assert r.passed
    assert r.signature_ok
    assert r.invariant_failures == []


def test_pre_reload_fails_on_signature_mismatch():
    art = _make_artifact()
    r = pre_reload_validation(
        art, verify_signature=_verifier_bad, bundle_bytes=b"bundle"
    )
    assert not r.passed
    assert not r.signature_ok


def test_pre_reload_fails_on_invariant_regressions():
    art = _make_artifact()
    r = pre_reload_validation(
        art,
        verify_signature=_verifier_ok,
        bundle_bytes=b"bundle",
        invariant_failures=["A.5.6: class_wise_ECE > 0.05"],
    )
    assert not r.passed
    assert r.signature_ok
    assert r.invariant_failures


def test_pre_reload_catches_exception_in_verifier():
    def _raises(*_a, **_k):
        raise RuntimeError("KMS down")

    art = _make_artifact()
    r = pre_reload_validation(
        art, verify_signature=_raises, bundle_bytes=b"bundle"
    )
    assert not r.passed
    assert not r.signature_ok


# --- canary_soak ---------------------------------------------------------


def test_canary_soak_passes_when_runner_reports_no_failures():
    art = _make_artifact()
    r = canary_soak(art, canary_invariant_runner=lambda _a: [])
    assert r.passed
    assert r.failures == []
    assert r.duration_minutes == 15


def test_canary_soak_fails_when_runner_reports_failures():
    art = _make_artifact()
    r = canary_soak(
        art, canary_invariant_runner=lambda _a: ["B.9.3: identifiability failed"]
    )
    assert not r.passed
    assert r.failures == ["B.9.3: identifiability failed"]


# --- shadow_mode_coverage_check ------------------------------------------


def test_shadow_check_passes_within_tolerance():
    r = shadow_mode_coverage_check(0.91, 0.90, tolerance_pp=0.02)
    assert r.passed
    assert r.deviation_pp == pytest.approx(0.01, abs=1e-9)


def test_shadow_check_fails_outside_tolerance():
    r = shadow_mode_coverage_check(0.86, 0.90, tolerance_pp=0.02)
    assert not r.passed
    assert r.deviation_pp == pytest.approx(0.04, abs=1e-9)


# --- Full rollout() orchestration ---------------------------------------


def test_rollout_promotes_on_clean_path():
    art = _make_artifact("cal-v2")
    now = datetime(2026, 5, 9, tzinfo=timezone.utc)
    report = rollout(
        art,
        bundle_bytes=b"bundle",
        verify_signature=_verifier_ok,
        canary_invariant_runner=lambda _a: [],
        config=RolloutConfig(),
        now=now,
        prev_artifact_id="cal-v1",
    )
    assert report.promoted
    assert report.artifact_id == "cal-v2"
    assert report.prev_artifact_id == "cal-v1"
    # Hot retention window starts at now + 48h by default.
    assert report.hot_retention_until is not None
    assert (report.hot_retention_until - now).total_seconds() == 48 * 3600


def test_rollout_raises_on_signature_mismatch():
    art = _make_artifact()
    with pytest.raises(SignatureMismatchError):
        rollout(
            art,
            bundle_bytes=b"bundle",
            verify_signature=_verifier_bad,
            canary_invariant_runner=lambda _a: [],
        )


def test_rollout_raises_on_invariant_failures():
    art = _make_artifact()
    with pytest.raises(InvariantFailureError):
        rollout(
            art,
            bundle_bytes=b"bundle",
            verify_signature=_verifier_ok,
            canary_invariant_runner=lambda _a: [],
            invariant_failures=["C.9.4: nli_revision empty"],
        )


def test_rollout_non_promotion_on_canary_failure():
    art = _make_artifact()
    report = rollout(
        art,
        bundle_bytes=b"bundle",
        verify_signature=_verifier_ok,
        canary_invariant_runner=lambda _a: ["canary flaky"],
        config=RolloutConfig(),
    )
    assert not report.promoted
    assert report.canary.failures == ["canary flaky"]
    assert report.hot_retention_until is None


# --- SIGHUP reloader ------------------------------------------------------


def test_sighup_reloader_trigger_calls_callback():
    called = []
    reloader = SIGHUPReloader(lambda: called.append(1))
    # We don't actually send SIGHUP in unit tests -- we call trigger().
    reloader.trigger()
    assert called == [1]
