"""Validated blue/green calibration artifact swap.

The ONLY supported path for calibration artifact swaps (v5 §OPERATIONS /
§TRUST). Manual swaps are a policy violation; this script is the one that
CI/CD and on-call-driven rollouts must call.

Flow:
  1. Load new artifact from ``config/calibration/<new_id>/``.
  2. Verify KMS signature over the artifact bundle.
  3. Start the new artifact in SHADOW mode in the rolling-out pod.
  4. Watch canary invariants (§A.5 / §B.9 / §C.9) for ``--canary-window``
     minutes.
  5. On pass: promote to production via SIGHUP / sidecar watcher; keep the
     previous id HOT for 48h for one-line rollback.
  6. On fail: leave production unchanged, log the rejected id.

Usage:
    python -m scripts.rollout_calibration --new cal-2026-q3
    python -m scripts.rollout_calibration --new cal-2026-q3 --canary-window 15m
    python -m scripts.rollout_calibration --rollback
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def _parse_duration(s: str) -> float:
    """'15m' -> 900.0, '48h' -> 172800.0, '30s' -> 30.0."""
    m = re.fullmatch(r"(\d+)([smh])", s)
    if not m:
        raise ValueError(f"duration must match N(s|m|h), got {s}")
    n, unit = int(m.group(1)), m.group(2)
    return {"s": n, "m": n * 60, "h": n * 3600}[unit]


def _delegate(
    new_id: str,
    canary_window_s: float,
    hot_retain_s: float,
    dry_run: bool,
) -> dict[str, object]:
    """Call judge.calibration.rollout.rollout(); return its report."""
    try:
        from judge.calibration.rollout import rollout
    except ImportError as exc:
        return {
            "ok": False,
            "reason": f"judge.calibration.rollout not available: {exc}",
            "new_id": new_id,
        }
    return rollout(
        new_id=new_id,
        canary_window_s=canary_window_s,
        hot_retain_s=hot_retain_s,
        dry_run=dry_run,
    )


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
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.rollback:
        try:
            from judge.calibration.rollout import rollback as do_rollback
        except ImportError as exc:
            print(f"rollout module unavailable: {exc}", file=sys.stderr)
            return 2
        report = do_rollback()
        print(json.dumps(report, indent=2, default=str))
        return 0 if report.get("ok") else 1

    report = _delegate(
        new_id=args.new_id,
        canary_window_s=args.canary_window,
        hot_retain_s=args.hot_retain,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2, default=str))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
