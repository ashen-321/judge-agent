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
    parser.add_argument("--seed", type=int, default=0, help="Random seed for calibration.")
    parser.add_argument(
        "--refuse-on-gate-fail",
        action="store_true",
        default=True,
        help="Exit non-zero if any §A.5/§B.9/§C.9 invariant fails.",
    )
    args = parser.parse_args(argv)

    try:
        from judge import __version__
        from judge.calibration.trainer import (
            CalibrationConfig,
            calibrate_all,
            load_calibration_items,
        )
        from judge.security.kms import FileKMSBackend
        from judge.security.signing import VerdictSigner
    except ImportError as exc:
        print(f"calibration trainer not available: {exc}", file=sys.stderr)
        return 2

    # Collect JSONL files from --raw directory
    raw_dir = args.raw
    if not raw_dir.is_dir():
        print(f"--raw must be a directory: {raw_dir}", file=sys.stderr)
        return 2
    jsonl_paths = sorted(raw_dir.glob("*.jsonl"))
    if not jsonl_paths:
        print(f"no .jsonl files found in {raw_dir}", file=sys.stderr)
        return 2

    # Load calibration items
    items = load_calibration_items(jsonl_paths)
    print(f"Loaded {len(items)} calibration items from {len(jsonl_paths)} file(s).")

    # Prepare output dir and signer
    args.out.mkdir(parents=True, exist_ok=True)
    kms_dir = args.out / "keys"
    kms = FileKMSBackend(kms_dir)
    signer = VerdictSigner(kms_backend=kms)

    # Build config
    config = CalibrationConfig(code_version=__version__, seed=args.seed)

    # Run pipeline
    result = calibrate_all(items, signer, config)

    # Write bundle
    bundle_path = args.out / "calibration_bundle.bin"
    bundle_path.write_bytes(result.bundle_bytes)

    # Report
    report = {
        "bundle_sha256": result.bundle_sha256,
        "bundle_path": str(bundle_path),
        "release_gate_passed": result.release_gate.passed,
        "invariant_failures": result.release_gate.failures,
        "stats": result.release_gate.stats,
    }
    print(json.dumps(report, indent=2, default=str))

    if args.refuse_on_gate_fail and not result.release_gate.passed:
        n = len(result.release_gate.failures)
        print(f"CALIBRATION BLOCKED: {n} invariant(s) failed.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
