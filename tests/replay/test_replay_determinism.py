"""Replay determinism — v5 §TRACEABILITY EXTENSIONS.

For each canary verdict, ``scripts/replay_verdict.py`` must regenerate the
deterministic fields byte-identically and list stochastic fields separately
with same-cluster checks.

In v1 we drive the byte_diff() function directly over a synthesized audit
record, rather than a full judge() run, so the determinism harness can be
proven end-to-end before every cluster has finalized. The full end-to-end
version (invoking judge() in replay mode) hooks in once providers/response
cache + orchestrator replay_mode land fully.
"""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.replay


@pytest.fixture
def sample_verdict() -> dict:
    return {
        "verdict_id": "vrd-test-replay-1",
        "verdict": {
            "label": "Conditionally_Trustworthy",
            "label_probabilities": {
                "Likely_Flawed": 0.05,
                "Unverified": 0.10,
                "Conditionally_Trustworthy": 0.65,
                "Trustworthy": 0.20,
            },
            "point_estimate_S": 0.63,
            "S_lambda": 0.60,
            "interval_S": {"lower": 0.49, "upper": 0.74, "method": "split_cp"},
            "prediction_set_label": {
                "set": ["Conditionally_Trustworthy", "Trustworthy"],
                "method": "RAPS",
                "alpha": 0.1,
            },
            "agreement_invariant": {"abs_diff_ord_vs_Slambda": 0.03, "threshold": 0.15, "passed": True},
        },
        "axes": [{"axis": "logical", "score": 0.82}],
        "rationale": {
            "claim_graph_ref": "sha256:fake-graph-abc",
            "prose": "Math is sound; grounding partial.",
            "load_bearing_claims": [],
            "dissent_log": [{"who": "juror_b", "note": "incremental"}],
        },
        "abstention": {"recommended": False, "reason": None},
        "calibration_metadata": {
            "calibration_set_id": "cal-2026-q2",
            "conformal_coverage_target": 0.9,
            "learned_thresholds": {"tau_reject": 0.4, "tau_accept": 0.75},
            "reliability_priors_learned": {"peer_reviewed": 0.84},
        },
        "provenance": {
            "calibration_set_id": "cal-2026-q2",
            "code_version": "0.5.0",
            "retrieval": {"snapshot_id": "snap-2026-04-30", "index_hash": "sha256:retrieval-abc"},
            "submission": {
                "submission_id": "sub-1",
                "tenant_id": "t-1",
                "submission_ts": "2026-05-09T00:00:00+00:00",
                "origin_hash": "sha256:origin",
            },
        },
    }


def test_byte_diff_identical_verdicts(sample_verdict):
    from scripts.replay_verdict import byte_diff

    diff = byte_diff(sample_verdict, sample_verdict)
    assert diff["deterministic_ok"] is True
    assert diff["deterministic_mismatches"] == []
    assert diff["stochastic_fields"] == []


def test_byte_diff_detects_score_drift(sample_verdict):
    from scripts.replay_verdict import byte_diff

    replayed = dict(sample_verdict)
    replayed["verdict"] = {**sample_verdict["verdict"], "point_estimate_S": 0.64}

    diff = byte_diff(sample_verdict, replayed)
    assert diff["deterministic_ok"] is False
    assert any(m["path"] == "verdict.point_estimate_S" for m in diff["deterministic_mismatches"])


def test_byte_diff_allows_stochastic_variation(sample_verdict):
    from scripts.replay_verdict import byte_diff

    replayed = dict(sample_verdict)
    # Prose differs; we expect it in stochastic_fields, NOT in the
    # deterministic_mismatches list.
    replayed["rationale"] = {
        **sample_verdict["rationale"],
        "prose": "Math is sound; grounding partial. Novelty incremental.",
    }
    diff = byte_diff(sample_verdict, replayed)
    assert diff["deterministic_ok"] is True
    assert any(f["path"] == "rationale.prose" for f in diff["stochastic_fields"])


def test_replay_env_is_hermetic(monkeypatch, sample_verdict):
    """_replay_judge sets JUDGE_REPLAY_HERMETIC=1 so providers refuse external network."""
    from scripts.replay_verdict import _replay_judge

    monkeypatch.delenv("JUDGE_REPLAY_HERMETIC", raising=False)
    _replay_judge(sample_verdict)
    assert os.environ.get("JUDGE_REPLAY_HERMETIC") == "1"
    assert os.environ.get("JUDGE_REPLAY_TENANT_SCOPE") == "t-1"


def test_replay_audit_log_lookup(tmp_path, sample_verdict):
    """_find_record returns the matching record or None."""
    from scripts.replay_verdict import _find_record
    import json

    # Build a minimal audit log with a single record whose verdict_hash we pick.
    audit_path = tmp_path / "audit.jsonl"
    rec = {
        "verdict_id": "v1",
        "verdict_hash": "deadbeef" * 8,
        "prev_hash": "0" * 64,
        "payload": sample_verdict,
    }
    audit_path.write_text(json.dumps(rec) + "\n")

    got = _find_record(audit_path, "deadbeef" * 8)
    assert got is not None
    assert got["verdict_hash"] == "deadbeef" * 8

    assert _find_record(audit_path, "0" * 64) is None
