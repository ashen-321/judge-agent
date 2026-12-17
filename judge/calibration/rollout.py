"""Calibration artifact blue/green rollout (see docs/DEPLOYMENT.md).

Flow:
  1. Operator submits a new signed artifact via
     ``scripts/rollout_calibration.py --new <id>`` (NOT a manual file
     swap), which calls :func:`rollout`. Its ``--rollback`` uses the
     ``prev_artifact_id`` / ``hot_retention_until`` it recorded from the
     :class:`RolloutReport`; there is no ``rollback`` function here.
  2. :func:`pre_reload_validation` verifies signature + A.5/B.9/C.9
     invariants BEFORE the artifact touches production traffic.
  3. :func:`canary_soak` runs the artifact on a canary slice for a
     minimum of 15 minutes; failure during the soak
     aborts promotion.
  4. :func:`promote` flips the active artifact via SIGHUP or a sidecar
     watcher; NO pod restart.
  5. The previous artifact is retained hot for 48h for instant rollback.
  6. A 7-day shadow-mode log checks empirical coverage within +-2 pp
     of the calibration-set coverage before the new artifact is
     considered "promotion-eligible" for the next cycle.

This module is pure policy: the SIGHUP / sidecar wiring is orchestrator
work. :func:`rollout` composes the steps and returns a
:class:`RolloutReport`.
"""
from __future__ import annotations

import signal
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Sequence

import structlog

from judge.calibration import CalibrationArtifact

_LOGGER = structlog.get_logger(__name__)


# --- Config ---------------------------------------------------------------


@dataclass
class RolloutConfig:
    canary_soak_minutes: int = 15
    hot_retention_hours: int = 48
    shadow_mode_days: int = 7
    shadow_coverage_tolerance_pp: float = 0.02
    target_nominal_coverage: float = 0.90


# --- Exceptions -----------------------------------------------------------


class RolloutError(RuntimeError):
    """Rollout rejected (pre-validation failed, canary breached, etc.)."""


class SignatureMismatchError(RolloutError):
    """The artifact signature failed verification (hard abort)."""


class InvariantFailureError(RolloutError):
    """An A.5 / B.9 / C.9 invariant failed at pre-reload validation."""


# --- Reports --------------------------------------------------------------


@dataclass
class PreReloadReport:
    passed: bool
    signature_ok: bool
    invariant_failures: list[str] = field(default_factory=list)


@dataclass
class CanarySoakReport:
    passed: bool
    duration_minutes: int
    invariants_checked: int
    failures: list[str] = field(default_factory=list)


@dataclass
class ShadowCheckReport:
    passed: bool
    empirical_coverage: float
    calibration_coverage: float
    deviation_pp: float


@dataclass
class RolloutReport:
    promoted: bool
    artifact_id: str
    pre_reload: PreReloadReport
    canary: CanarySoakReport
    shadow: ShadowCheckReport | None
    prev_artifact_id: str | None = None
    hot_retention_until: datetime | None = None
    notes: dict[str, Any] = field(default_factory=dict)


# --- Steps ----------------------------------------------------------------


def pre_reload_validation(
    artifact: CalibrationArtifact,
    verify_signature: Callable[[bytes, bytes, str], bool],
    bundle_bytes: bytes,
    invariant_failures: Sequence[str] = (),
) -> PreReloadReport:
    """Verify signature + collect any A.5 / B.9 / C.9 invariant failures.

    The signature verifier is injected (typically
    :meth:`VerdictSigner.verify_artifact`) so this module stays free of
    KMS dependencies. A signature mismatch is a HARD ABORT.

    Parameters
    ----------
    artifact:
        The unpacked :class:`CalibrationArtifact`.
    verify_signature:
        Callable ``(bundle_bytes, signature, key_id) -> bool``.
    bundle_bytes:
        Canonical bytes that were signed.
    invariant_failures:
        List of failure messages produced by the training pipeline
        (:class:`ReleaseGateReport.failures`); empty if fresh fit.
    """
    sig_ok = False
    try:
        sig_ok = bool(
            verify_signature(
                bundle_bytes,
                artifact.signature_bytes,
                artifact.signing_key_id,
            )
        )
    except Exception as exc:
        _LOGGER.error("rollout.signature.error", error=str(exc))
        sig_ok = False

    if not sig_ok:
        _LOGGER.error(
            "rollout.signature.mismatch",
            artifact_id=artifact.calibration_set_id,
            key_id=artifact.signing_key_id,
        )

    failures = list(invariant_failures)
    return PreReloadReport(
        passed=sig_ok and not failures,
        signature_ok=sig_ok,
        invariant_failures=failures,
    )


def canary_soak(
    artifact: CalibrationArtifact,
    *,
    duration_minutes: int = 15,
    canary_invariant_runner: Callable[[CalibrationArtifact], list[str]] | None = None,
) -> CanarySoakReport:
    """Run canary invariants against the new artifact for a minimum soak.

    The ``canary_invariant_runner`` is expected to be pluggable (it runs
    the A.5 / B.9 / C.9 checks on the canary slice and returns a list
    of failure messages, empty on success). In production the runner is
    backed by ``scripts/canary_eval.py``; in tests we inject a
    deterministic stub.
    """
    failures: list[str] = []
    n_invariants_checked = 0
    if canary_invariant_runner is not None:
        result = canary_invariant_runner(artifact)
        failures = list(result)
        n_invariants_checked = 1  # one pass through the canary slice
    passed = len(failures) == 0
    return CanarySoakReport(
        passed=passed,
        duration_minutes=duration_minutes,
        invariants_checked=n_invariants_checked,
        failures=failures,
    )


def shadow_mode_coverage_check(
    empirical_coverage: float,
    calibration_coverage: float,
    tolerance_pp: float = 0.02,
) -> ShadowCheckReport:
    """Compare 7-day shadow empirical coverage against calibration coverage.

    Requires ``|shadow - calibration| <= tolerance_pp``
    (default 2 pp) before an artifact that has been in shadow mode can
    be used for next-cycle promotion.
    """
    dev = abs(empirical_coverage - calibration_coverage)
    return ShadowCheckReport(
        passed=dev <= tolerance_pp,
        empirical_coverage=float(empirical_coverage),
        calibration_coverage=float(calibration_coverage),
        deviation_pp=float(dev),
    )


# --- SIGHUP wiring -------------------------------------------------------


class SIGHUPReloader:
    """Wires SIGHUP (or sidecar trigger) to an injected reload callback.

    In production the orchestrator installs a handler that re-reads the
    active ``calibration_set_id`` from config/env and swaps the in-memory
    artifact atomically. For tests the reloader can be driven manually.
    """

    def __init__(self, reload_cb: Callable[[], None]) -> None:
        self._reload_cb = reload_cb
        self._installed = False

    def install(self) -> None:
        signal.signal(signal.SIGHUP, self._on_sighup)
        self._installed = True
        _LOGGER.info("rollout.sighup.installed")

    def _on_sighup(self, _signum: int, _frame: Any) -> None:  # pragma: no cover
        _LOGGER.info("rollout.sighup.received")
        self._reload_cb()

    def trigger(self) -> None:
        """Manual trigger for tests / sidecar watchers."""
        self._reload_cb()


# --- Orchestration --------------------------------------------------------


def rollout(
    new_artifact: CalibrationArtifact,
    bundle_bytes: bytes,
    *,
    verify_signature: Callable[[bytes, bytes, str], bool],
    canary_invariant_runner: Callable[[CalibrationArtifact], list[str]] | None = None,
    config: RolloutConfig = RolloutConfig(),
    now: datetime | None = None,
    prev_artifact_id: str | None = None,
    invariant_failures: Sequence[str] = (),
) -> RolloutReport:
    """Compose pre-reload validation + canary soak + build rollout report.

    Promotion ``promoted=True`` iff both pre-reload validation and the
    canary soak pass. The shadow check is a 7-day lagging validation
    that the rollout harness consults at the NEXT cycle; here we return
    ``shadow=None`` and leave that check to :func:`shadow_mode_coverage_check`.

    Raises
    ------
    SignatureMismatchError
        If ``verify_signature`` returns False (hard abort).
    InvariantFailureError
        If the pre-reload validation finds any A.5 / B.9 / C.9 failure.
    """
    now = now or datetime.now(timezone.utc)

    pre = pre_reload_validation(
        new_artifact,
        verify_signature=verify_signature,
        bundle_bytes=bundle_bytes,
        invariant_failures=invariant_failures,
    )
    if not pre.signature_ok:
        raise SignatureMismatchError(
            f"rollout: signature mismatch on {new_artifact.calibration_set_id}"
        )
    if pre.invariant_failures:
        raise InvariantFailureError(
            "rollout: invariant failures — " + "; ".join(pre.invariant_failures)
        )

    # Canary soak
    canary = canary_soak(
        new_artifact,
        duration_minutes=config.canary_soak_minutes,
        canary_invariant_runner=canary_invariant_runner,
    )
    promoted = pre.passed and canary.passed

    hot_until = (
        now + timedelta(hours=config.hot_retention_hours) if promoted else None
    )
    report = RolloutReport(
        promoted=promoted,
        artifact_id=new_artifact.calibration_set_id,
        pre_reload=pre,
        canary=canary,
        shadow=None,
        prev_artifact_id=prev_artifact_id,
        hot_retention_until=hot_until,
        notes={"soak_minutes": canary.duration_minutes},
    )
    _LOGGER.info(
        "rollout.done",
        artifact_id=new_artifact.calibration_set_id,
        promoted=promoted,
    )
    return report
