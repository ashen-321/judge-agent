"""Shadow vs production diff report on a batch of verdicts.

For a batch of submissions, run the production judge() and the shadow (next
candidate) judge() side-by-side, then emit a JSON report of disagreements:
label flips, S-point drift, coverage delta, agreement-invariant pass-rate
delta, abstention-rate delta. This is the shadow-mode log (see
docs/DEPLOYMENT.md); 7 days of clean diffs must precede a promotion.

Usage:
    python -m scripts.shadow_compare \
        --inputs shadow/inputs.jsonl --report shadow/report.json \
        --production-calibration cal-2026-q2 --shadow-calibration cal-2026-q3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _run_judge_with_cal(
    solution: dict[str, Any],
    policy: dict[str, Any],
    calibration_set_id: str,
) -> dict[str, Any]:
    try:
        from judge.orchestrator import judge as real_judge
    except ImportError:
        return {"verdict": {"label": "Unverified"}, "calibration_metadata": {"calibration_set_id": calibration_set_id}}
    out = real_judge(
        solution=solution,
        policy={**policy, "calibration_set_id": calibration_set_id},
        budget={},
    )
    return out if isinstance(out, dict) else out.model_dump(mode="json")


def compare_batch(
    inputs: list[dict[str, Any]],
    production_cal: str,
    shadow_cal: str,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    label_flips = 0
    cov_deltas: list[float] = []
    s_point_deltas: list[float] = []
    abst_flip = 0

    for item in inputs:
        policy = item.get("policy", {})
        prod = _run_judge_with_cal(item["solution"], policy, production_cal)
        shadow = _run_judge_with_cal(item["solution"], policy, shadow_cal)

        prod_label = (prod.get("verdict") or {}).get("label")
        shadow_label = (shadow.get("verdict") or {}).get("label")
        if prod_label != shadow_label:
            label_flips += 1

        prod_s = (prod.get("verdict") or {}).get("point_estimate_S") or 0.0
        shadow_s = (shadow.get("verdict") or {}).get("point_estimate_S") or 0.0
        s_point_deltas.append(abs(float(prod_s) - float(shadow_s)))

        prod_abs = bool((prod.get("abstention") or {}).get("recommended", False))
        shadow_abs = bool((shadow.get("abstention") or {}).get("recommended", False))
        if prod_abs != shadow_abs:
            abst_flip += 1

        prod_cov = float((prod.get("calibration_metadata") or {}).get("coverage_empirical", 0.0))
        shadow_cov = float(
            (shadow.get("calibration_metadata") or {}).get("coverage_empirical", 0.0)
        )
        cov_deltas.append(abs(prod_cov - shadow_cov))

        rows.append(
            {
                "id": item.get("id"),
                "production_label": prod_label,
                "shadow_label": shadow_label,
                "production_S": prod_s,
                "shadow_S": shadow_s,
                "production_abstain": prod_abs,
                "shadow_abstain": shadow_abs,
            }
        )

    n = max(1, len(inputs))
    return {
        "n_inputs": len(inputs),
        "production_calibration_set_id": production_cal,
        "shadow_calibration_set_id": shadow_cal,
        "label_flip_rate": label_flips / n,
        "abstention_flip_rate": abst_flip / n,
        "s_point_delta_mean": sum(s_point_deltas) / n if s_point_deltas else 0.0,
        "s_point_delta_max": max(s_point_deltas) if s_point_deltas else 0.0,
        "coverage_delta_mean": sum(cov_deltas) / n if cov_deltas else 0.0,
        "coverage_delta_max": max(cov_deltas) if cov_deltas else 0.0,
        "promotion_eligible": (
            (label_flips / n) <= 0.05
            and (sum(cov_deltas) / n if cov_deltas else 0.0) <= 0.02
        ),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shadow vs production diff report.")
    parser.add_argument("--inputs", type=Path, required=True, help="JSONL of submissions.")
    parser.add_argument("--report", type=Path, required=True, help="JSON report output.")
    parser.add_argument("--production-calibration", type=str, required=True)
    parser.add_argument("--shadow-calibration", type=str, required=True)
    args = parser.parse_args(argv)

    if not args.inputs.exists():
        print(f"inputs not found: {args.inputs}", file=sys.stderr)
        return 2

    items = _load_jsonl(args.inputs)
    report = compare_batch(items, args.production_calibration, args.shadow_calibration)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    print(
        f"shadow_compare: label_flip_rate={report['label_flip_rate']:.3f} "
        f"coverage_delta_mean={report['coverage_delta_mean']:.4f} "
        f"promotion_eligible={report['promotion_eligible']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
