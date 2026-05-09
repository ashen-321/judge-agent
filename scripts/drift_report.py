"""Provider model-revision drift summary report.

Reads drift probe outputs (one per registered model) and emits a single
rollup JSON: per-model distance, threshold, recent samples, auto-quarantine
status, and whether on-call should be paged. Pairs with the Prometheus
alert ``ProviderDriftDetected`` / ``ProviderDriftProbeStale``.

Usage:
    python -m scripts.drift_report --probes-dir data/drift_probes --out drift.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any


def _load_probe_file(path: Path) -> list[dict[str, Any]]:
    """JSONL; each line a drift probe record {model_id, provider, distance, ts}."""
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def summarize(probes_dir: Path, threshold_override: float | None = None) -> dict[str, Any]:
    per_model: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(probes_dir.glob("*.jsonl")):
        for rec in _load_probe_file(p):
            key = rec.get("model_id", p.stem)
            per_model.setdefault(key, []).append(rec)

    quarantine = os.environ.get("DRIFT_AUTO_QUARANTINE", "0") in ("1", "true", "True")
    models: list[dict[str, Any]] = []
    n_over = 0
    for model_id, recs in per_model.items():
        distances = [float(r["distance"]) for r in recs if "distance" in r]
        if not distances:
            continue
        thresholds = [float(r.get("threshold", 0.0)) for r in recs if "threshold" in r]
        threshold = threshold_override if threshold_override is not None else (
            max(thresholds) if thresholds else 0.0
        )
        last = recs[-1]
        over = last.get("distance", 0.0) > threshold
        if over:
            n_over += 1
        models.append(
            {
                "model_id": model_id,
                "provider": last.get("provider"),
                "n_probes": len(recs),
                "distance_mean": statistics.fmean(distances),
                "distance_p95": _p95(distances),
                "latest_distance": last.get("distance"),
                "latest_ts": last.get("ts"),
                "threshold": threshold,
                "over_threshold": over,
                "quarantined": bool(over and quarantine),
            }
        )

    return {
        "n_models": len(models),
        "n_over_threshold": n_over,
        "auto_quarantine_enabled": quarantine,
        "models": models,
        "page_oncall": any(m["over_threshold"] for m in models),
    }


def _p95(xs: list[float]) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(0.95 * (len(xs) - 1)))))
    return xs[k]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Provider drift rollup report.")
    parser.add_argument("--probes-dir", type=Path, default=Path("data/drift_probes"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args(argv)

    if not args.probes_dir.exists():
        print(f"probes dir not found: {args.probes_dir}", file=sys.stderr)
        return 2

    report = summarize(args.probes_dir, threshold_override=args.threshold)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
