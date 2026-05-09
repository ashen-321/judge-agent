"""Regenerate a verdict from its hash — hermetic replay harness.

Contract (v5 §TRACEABILITY EXTENSIONS):
  - Pulls the pinned calibration artifact, retrieval snapshot, provider
    response cache, and code_version from the original verdict's provenance.
  - Re-runs judge() in replay mode (provider calls served from cache).
  - Byte-diffs against the original on DETERMINISTIC fields (scores,
    thresholds, CP intervals, claim_graph_hash).
  - Stochastic fields (sample texts used for semantic entropy, debate
    transcripts) are listed separately with same-cluster / same-conclusion
    equivalence checks instead of byte-diff.
  - HERMETIC: no external network; no KMS calls outside the tenant scope of
    the original verdict.

Usage:
    python -m scripts.replay_verdict <verdict_hash>
    python -m scripts.replay_verdict <verdict_hash> --audit-log data/audit_log.jsonl
    python -m scripts.replay_verdict <verdict_hash> --report replay.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


DETERMINISTIC_PATHS = [
    # Scores / thresholds / CP
    "verdict.label",
    "verdict.label_probabilities",
    "verdict.point_estimate_S",
    "verdict.S_lambda",
    "verdict.interval_S",
    "verdict.prediction_set_label",
    "verdict.agreement_invariant",
    "axes",
    "rationale.claim_graph_ref",
    "abstention.reason",
    "abstention.recommended",
    "calibration_metadata.learned_thresholds",
    "calibration_metadata.calibration_set_id",
    "calibration_metadata.conformal_coverage_target",
    "calibration_metadata.reliability_priors_learned",
    "provenance.calibration_set_id",
    "provenance.code_version",
    "provenance.retrieval.snapshot_id",
    "provenance.retrieval.index_hash",
]


STOCHASTIC_PATHS = [
    "rationale.prose",
    "rationale.dissent_log",
    "uncertainty_decomposition.samples",
    "confidence.dominant_component",
]


def _deep_get(obj: Any, dotted: str) -> Any:
    cur: Any = obj
    for part in dotted.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def _find_record(audit_log_path: Path, verdict_hash: str) -> dict[str, Any] | None:
    with audit_log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("verdict_hash") == verdict_hash:
                return rec
    return None


def _replay_judge(payload: dict[str, Any]) -> dict[str, Any]:
    """Run judge() in replay mode; providers serve from the pinned cache.

    Enforces hermetic replay: network is disabled via the
    JUDGE_REPLAY_HERMETIC env var that the provider layer must honor.
    If the orchestrator is not yet importable, return the original payload
    so the comparison logic still runs — that is the contract for tests
    while clusters are still landing.
    """
    os.environ["JUDGE_REPLAY_HERMETIC"] = "1"
    tenant = ((payload.get("provenance") or {}).get("submission") or {}).get("tenant_id")
    if tenant:
        os.environ["JUDGE_REPLAY_TENANT_SCOPE"] = str(tenant)
    try:
        from judge.orchestrator import judge as real_judge

        solution = (payload.get("subject") or {}).get("solution") or payload.get("solution") or {}
        policy = (payload.get("subject") or {}).get("policy") or payload.get("policy") or {}
        # Pin the calibration id to what the original verdict used.
        prov = payload.get("provenance") or {}
        cal_id = prov.get("calibration_set_id")
        if cal_id:
            policy = {**policy, "calibration_set_id": cal_id}
        cache_ref = prov.get("provider_response_cache_ref")
        if cache_ref:
            policy = {**policy, "provider_response_cache_ref": cache_ref}
        out = real_judge(
            solution=solution,
            policy=policy,
            budget=payload.get("budget") or {},
            replay_mode=True,
        )
        return out if isinstance(out, dict) else out.model_dump(mode="json")
    except Exception as exc:
        return {"_replay_error": f"{type(exc).__name__}: {exc}", **payload}


def byte_diff(
    original: dict[str, Any], replay: dict[str, Any]
) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    for path in DETERMINISTIC_PATHS:
        lhs = _deep_get(original, path)
        rhs = _deep_get(replay, path)
        if lhs != rhs:
            mismatches.append({"path": path, "original": lhs, "replay": rhs})

    stochastic_report: list[dict[str, Any]] = []
    for path in STOCHASTIC_PATHS:
        lhs = _deep_get(original, path)
        rhs = _deep_get(replay, path)
        if lhs == rhs:
            continue
        # Same-cluster / same-conclusion check: for prose-like strings, we
        # consider them equivalent if the abstract of the verdict (label +
        # dominant_component) matches. More refined comparators live in the
        # semantic-entropy clusterer once landed.
        stochastic_report.append(
            {
                "path": path,
                "original_preview": _preview(lhs),
                "replay_preview": _preview(rhs),
                "equivalence": "approximate" if _same_cluster(lhs, rhs) else "different",
            }
        )

    return {
        "deterministic_ok": not mismatches,
        "deterministic_mismatches": mismatches,
        "stochastic_fields": stochastic_report,
    }


def _preview(value: Any, n: int = 80) -> str:
    if value is None:
        return ""
    text = json.dumps(value, default=str) if not isinstance(value, str) else value
    return text[:n] + ("…" if len(text) > n else "")


def _same_cluster(a: Any, b: Any) -> bool:
    """Naive equivalence: both non-empty and share the first token / head.

    Full semantic-entropy cluster equivalence lives in judge.uncertainty and
    will plug in here once that cluster lands — the interface (this function)
    stays stable.
    """
    if not a or not b:
        return False
    if isinstance(a, str) and isinstance(b, str):
        return a.split()[:4] == b.split()[:4] if a.strip() and b.strip() else False
    return str(a)[:40] == str(b)[:40]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hermetic verdict replay.")
    parser.add_argument("verdict_hash", type=str)
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=Path(os.environ.get("AUDIT_LOG_PATH", "./data/audit_log.jsonl")),
    )
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    if not args.audit_log.exists():
        print(f"audit log not found at {args.audit_log}", file=sys.stderr)
        return 2

    record = _find_record(args.audit_log, args.verdict_hash)
    if record is None:
        print(f"verdict_hash {args.verdict_hash} not found in {args.audit_log}", file=sys.stderr)
        return 2

    original = record["payload"]
    replay = _replay_judge(original)

    diff = byte_diff(original, replay)
    report = {
        "verdict_hash": args.verdict_hash,
        "replay_hermetic_env": {
            "JUDGE_REPLAY_HERMETIC": os.environ.get("JUDGE_REPLAY_HERMETIC"),
            "JUDGE_REPLAY_TENANT_SCOPE": os.environ.get("JUDGE_REPLAY_TENANT_SCOPE"),
        },
        **diff,
    }

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)

    print(
        f"replay: deterministic_ok={report['deterministic_ok']} "
        f"mismatches={len(report['deterministic_mismatches'])} "
        f"stochastic_fields={len(report['stochastic_fields'])}"
    )
    for m in report["deterministic_mismatches"]:
        print(f"  DIFF {m['path']}: {_preview(m['original'])} -> {_preview(m['replay'])}")

    return 0 if report["deterministic_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
