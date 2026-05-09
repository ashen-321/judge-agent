"""Run the end-to-end calibration pipeline.

Thin wrapper over ``judge.calibration.trainer.calibrate_all()``. Retained as a
separate script so operators don't need to know the module path.

Usage:
    python -m scripts.calibrate --raw calibration/raw --out config/calibration
    python -m scripts.calibrate --raw calibration/raw --out config/calibration \
                                --profile standard_research
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end calibration pipeline.")
    parser.add_argument("--raw", type=Path, required=True, help="Directory of labeled JSONL items.")
    parser.add_argument("--out", type=Path, required=True, help="Calibration artifact output dir.")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument(
        "--refuse-on-gate-fail",
        action="store_true",
        default=True,
        help="Exit non-zero if any §A.5/§B.9/§C.9 invariant fails.",
    )
    args = parser.parse_args(argv)

    try:
        from judge.calibration.trainer import calibrate_all
    except ImportError as exc:
        print(f"calibration trainer not available: {exc}", file=sys.stderr)
        return 2

    report = calibrate_all(
        raw_dir=args.raw,
        out_dir=args.out,
        profile=args.profile,
    )

    print(json.dumps(report, indent=2, default=str))

    if args.refuse_on_gate_fail and not report.get("all_invariants_passed", False):
        failed = report.get("invariant_failures", [])
        print(f"CALIBRATION BLOCKED: {len(failed)} invariant(s) failed.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
