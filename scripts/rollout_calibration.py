"""Validated blue/green calibration artifact swap.

The ONLY supported path for calibration artifact swaps (see
docs/DEPLOYMENT.md). Manual swaps are a policy violation; this script is the one that
CI/CD and on-call-driven rollouts must call.

Wired to ``judge.calibration.rollout.rollout()``:
  1. Load ``<root>/<new_id>/artifact.json`` (written by ``scripts/calibrate.py``;
     ``--root`` defaults to ``$JUDGE_CALIBRATION_ROOT``, else ``./calibration``).
  2. Verify the artifact signature with the FileKMSBackend keys in ``--keys``
     (default ``<root>/keys``). Unsigned or mismatched artifacts are rejected.
  3. Run the canary soak step (``--canary-window``). No canary slice is wired
     into this CLI, so the soak checks zero invariants; run
     ``scripts/canary_eval.py`` separately as the canary gate.
  4. On promotion, record ``active_id`` / ``prev_id`` / ``hot_retention_until``
     in ``<root>/rollout_state.json`` (``--hot-retain``, default 48h).
  5. On failure, leave the state unchanged and report the rejected id.

``--rollback`` swaps back to ``prev_id`` while it is still within its hot
retention window. Neither path changes the running server: the runtime reads
``JUDGE_CALIBRATION_ID``, so set it to the reported ``active_id`` and reload
(SIGHUP / sidecar watcher, or restart). ``--dry-run`` reports without writing
the state file.

Usage:
    python -m scripts.rollout_calibration --new cal-2026-q3
    python -m scripts.rollout_calibration --new cal-2026-q3 --canary-window 15m
    python -m scripts.rollout_calibration --rollback
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

_STATE_FILE = "rollout_state.json"


def _parse_duration(s: str) -> float:
    """'15m' -> 900.0, '48h' -> 172800.0, '30s' -> 30.0."""
    m = re.fullmatch(r"(\d+)([smh])", s)
    if not m:
        raise ValueError(f"duration must match N(s|m|h), got {s}")
    n, unit = int(m.group(1)), m.group(2)
    return {"s": n, "m": n * 60, "h": n * 3600}[unit]


def _default_root() -> Path:
    return Path(os.environ.get("JUDGE_CALIBRATION_ROOT", "./calibration"))


def _read_state(root: Path) -> dict[str, object]:
    path = root / _STATE_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_state(root: Path, state: dict[str, object]) -> None:
    (root / _STATE_FILE).write_text(json.dumps(state, indent=2), encoding="utf-8")


def _delegate(
    new_id: str,
    canary_window_s: float,
    hot_retain_s: float,
    dry_run: bool,
    root: Path,
    keys_dir: Path,
) -> dict[str, object]:
    """Call judge.calibration.rollout.rollout(); return its report."""
    try:
        from judge.calibration import CalibrationArtifact
        from judge.calibration.loader import signed_bundle_bytes
        from judge.calibration.rollout import RolloutConfig, RolloutError, rollout
        from judge.security.kms import FileKMSBackend
        from judge.security.signing import VerdictSigner
    except ImportError as exc:
        return {
            "ok": False,
            "reason": f"judge.calibration.rollout not available: {exc}",
            "new_id": new_id,
        }

    artifact_path = root / new_id / "artifact.json"
    if not artifact_path.exists():
        return {"ok": False, "reason": f"artifact not found: {artifact_path}", "new_id": new_id}
    raw = json.loads(artifact_path.read_text(encoding="utf-8"))
    artifact = CalibrationArtifact(
        calibration_set_id=str(raw.get("calibration_set_id", "")),
        code_version=str(raw.get("code_version") or ""),
        signature_bytes=bytes.fromhex(raw.get("signature_bytes") or ""),
        signing_key_id=str(raw.get("signing_key_id") or ""),
    )
    if artifact.calibration_set_id != new_id:
        return {
            "ok": False,
            "reason": f"calibration_set_id {artifact.calibration_set_id!r} != {new_id!r}",
            "new_id": new_id,
        }

    def verify_signature(bundle: bytes, signature: bytes, key_id: str) -> bool:
        # Don't let FileKMSBackend bootstrap a fresh keyring here.
        if not signature or not key_id or not (keys_dir / "keyring.json").exists():
            return False
        signer = VerdictSigner(kms_backend=FileKMSBackend(keys_dir))
        return signer.verify_artifact(bundle, signature, key_id)

    prev_id = _read_state(root).get("active_id")
    config = RolloutConfig(
        canary_soak_minutes=int(canary_window_s // 60),
        hot_retention_hours=int(hot_retain_s // 3600),
    )
    try:
        report = rollout(
            artifact,
            signed_bundle_bytes(raw),
            verify_signature=verify_signature,
            config=config,
            prev_artifact_id=str(prev_id) if prev_id else None,
        )
    except RolloutError as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}", "new_id": new_id}

    result: dict[str, object] = {
        "ok": report.promoted,
        "new_id": new_id,
        "dry_run": dry_run,
        "report": dataclasses.asdict(report),
    }
    if report.promoted:
        if not dry_run:
            _write_state(
                root,
                {
                    "active_id": new_id,
                    "prev_id": report.prev_artifact_id,
                    "hot_retention_until": report.hot_retention_until.isoformat()
                    if report.hot_retention_until
                    else None,
                },
            )
        result["next_step"] = f"set JUDGE_CALIBRATION_ID={new_id} and reload the server"
    return result


def _rollback(root: Path, dry_run: bool) -> dict[str, object]:
    """Swap the active id back to the previous id while it is still hot."""
    state = _read_state(root)
    prev_id = state.get("prev_id")
    if not prev_id:
        return {"ok": False, "reason": f"no previous id recorded in {root / _STATE_FILE}"}
    until = state.get("hot_retention_until")
    if until and datetime.fromisoformat(str(until)) < datetime.now(timezone.utc):
        return {"ok": False, "reason": f"previous id {prev_id} left hot retention at {until}"}
    if not (root / str(prev_id) / "artifact.json").exists():
        return {"ok": False, "reason": f"previous artifact missing: {root / str(prev_id)}"}
    if not dry_run:
        _write_state(root, {"active_id": prev_id, "prev_id": None, "hot_retention_until": None})
    return {
        "ok": True,
        "active_id": prev_id,
        "rolled_back_from": state.get("active_id"),
        "dry_run": dry_run,
        "next_step": f"set JUDGE_CALIBRATION_ID={prev_id} and reload the server",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validated calibration artifact rollout.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--new", type=str, dest="new_id", help="New calibration_set_id to promote.")
    group.add_argument("--rollback", action="store_true", help="Revert to the previously hot id.")

    parser.add_argument(
        "--canary-window",
        type=_parse_duration,
        default=_parse_duration("15m"),
        help="How long the new artifact runs in shadow mode before promotion.",
    )
    parser.add_argument(
        "--hot-retain",
        type=_parse_duration,
        default=_parse_duration("48h"),
        help="Keep the previous id hot for this long to enable one-line rollback.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=_default_root(),
        help="Calibration root (default $JUDGE_CALIBRATION_ROOT, else ./calibration).",
    )
    parser.add_argument(
        "--keys",
        type=Path,
        default=None,
        help="FileKMSBackend key dir used to verify signatures (default <root>/keys).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.rollback:
        report = _rollback(args.root, args.dry_run)
        print(json.dumps(report, indent=2, default=str))
        return 0 if report.get("ok") else 1

    report = _delegate(
        new_id=args.new_id,
        canary_window_s=args.canary_window,
        hot_retain_s=args.hot_retain,
        dry_run=args.dry_run,
        root=args.root,
        keys_dir=args.keys or args.root / "keys",
    )
    print(json.dumps(report, indent=2, default=str))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
