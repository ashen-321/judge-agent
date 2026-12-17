"""Run the end-to-end calibration pipeline.

Thin wrapper over ``judge.calibration.trainer.calibrate_all()``. Retained as a
separate script so operators don't need to know the module path.

Usage:
    python -m scripts.calibrate --raw <labeled_jsonl_dir> --out <calibration_root> \
        --nli-revision <pinned_nli_revision>
    python -m scripts.calibrate --raw calibration/raw --out calibration \
        --nli-revision <pinned_nli_revision> --seed 0

``--nli-revision`` is required in practice: release gate C.9.4 rejects an
artifact with an empty NLI revision.

Outputs (the layout ``judge.calibration.loader`` reads, so point ``--out`` at
``$JUDGE_CALIBRATION_ROOT``, default ``./calibration``):
    <out>/<calibration_set_id>/artifact.json  canonical JSON of the fitted
                                              artifact plus its signature
                                              (``signature_bytes`` hex,
                                              ``signing_key_id``, ``signed_at``)
    <out>/keys/                               FileKMSBackend signing keys

Load it with ``JUDGE_CALIBRATION_ID=<calibration_set_id>``, or promote it with
``scripts/rollout_calibration.py --new <calibration_set_id>``. A release-gate
failure raises ``CalibrationInvariantError`` from ``calibrate_all()`` and no
artifact is written (the ``keys/`` dir may already have been bootstrapped).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end calibration pipeline.")
    parser.add_argument("--raw", type=Path, required=True, help="Directory of labeled JSONL items.")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Calibration root ($JUDGE_CALIBRATION_ROOT); the artifact goes to <out>/<id>/.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for calibration.")
    parser.add_argument(
        "--nli-revision",
        default="",
        help="Pinned NLI model revision recorded on the artifact (release gate C.9.4 "
        "fails if empty).",
    )
    parser.add_argument(
        "--refuse-on-gate-fail",
        action="store_true",
        default=True,
        help="Exit non-zero if any §A.5/§B.9/§C.9 invariant fails.",
    )
    args = parser.parse_args(argv)

    try:
        from judge import __version__
        from judge.calibration.loader import signed_bundle_bytes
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
    config = CalibrationConfig(
        code_version=__version__, seed=args.seed, nli_revision=args.nli_revision
    )

    # Run pipeline
    result = calibrate_all(items, signer, config)

    # Write <out>/<id>/artifact.json: the signed canonical payload + signature.
    art = result.artifact
    record = json.loads(result.bundle_bytes)
    record["signature_bytes"] = art.signature_bytes.hex()
    record["signing_key_id"] = art.signing_key_id
    record["signed_at"] = art.signed_at.isoformat() if art.signed_at else None
    if signed_bundle_bytes(record) != result.bundle_bytes:
        print("artifact.json would not reproduce the signed bytes; not writing.", file=sys.stderr)
        return 1
    artifact_dir = args.out / art.calibration_set_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "artifact.json"
    artifact_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")

    # Report
    report = {
        "calibration_set_id": art.calibration_set_id,
        "bundle_sha256": result.bundle_sha256,
        "artifact_path": str(artifact_path),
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
