"""Unit tests for `judge/verifiers/retrieval.py`.

Verifies that the retrieval verifier:
    * Refuses when `policy.requires_network=True`.
    * Fails-closed on index-hash mismatch against `.manifest.json`.
    * Returns SUPPORTED on a lexical-overlap match; UNVERIFIABLE otherwise.
    * Does NOT hit the network under any circumstance.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from judge.verifiers.retrieval import (
    RetrievalIndexMismatch,
    RetrievalSnapshot,
    RetrievalVerifier,
)
from schemas.evidence import VerifierStatus


pytestmark = pytest.mark.unit


def _write_snapshot(tmp: Path, docs: list[dict], manifest: dict | None = None) -> Path:
    jsonl = tmp / "snap.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d) + "\n")
    if manifest is not None:
        (tmp / "snap.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return jsonl


def _doc(i: int, text: str, source_type: str = "peer_reviewed") -> dict:
    return {
        "doc_id": f"d{i}",
        "source_uri": f"uri://{i}",
        "source_type": source_type,
        "text": text,
        "content_hash": f"sha256:{i:064x}",
        "reliability_prior": 0.85,
    }


def test_load_snapshot_no_manifest_computes_index_hash(tmp_path):
    docs = [_doc(1, "the CV2 identity is Var over mu squared")]
    jsonl = _write_snapshot(tmp_path, docs)
    snap = RetrievalSnapshot.load(str(jsonl))
    assert snap.snapshot_id == "snap"
    assert snap.index_hash.startswith("sha256:")
    assert len(snap.docs) == 1


def test_load_snapshot_manifest_mismatch_raises(tmp_path):
    docs = [_doc(1, "body body body")]
    jsonl = _write_snapshot(
        tmp_path,
        docs,
        manifest={"snapshot_id": "snap-xx", "index_hash": "sha256:deadbeef"},
    )
    with pytest.raises(RetrievalIndexMismatch):
        RetrievalSnapshot.load(str(jsonl))


def test_verifier_refuses_when_requires_network(tmp_path, bb, ctx, make_claim_fx):
    docs = [_doc(1, "the CV2 identity is Var over mu squared")]
    jsonl = _write_snapshot(tmp_path, docs)
    v = RetrievalVerifier.from_jsonl(str(jsonl))
    ctx.policy.requires_network = True
    claim = make_claim_fx("CV2 identity uses Var over mu squared")
    r = v.run(claim, bb, ctx)
    assert r.degraded is True
    assert r.error == "network_required"


def test_verifier_refuses_on_snapshot_id_mismatch(tmp_path, bb, ctx, make_claim_fx):
    docs = [_doc(1, "expert usage coefficient of variation loss")]
    jsonl = _write_snapshot(tmp_path, docs)
    v = RetrievalVerifier.from_jsonl(str(jsonl))
    ctx.retrieval_snapshot_id = "some-other-snapshot"
    claim = make_claim_fx("expert usage coefficient of variation loss")
    r = v.run(claim, bb, ctx)
    assert r.degraded is True
    assert "snapshot_mismatch" in (r.error or "")


def test_verifier_supports_when_lexical_match(tmp_path, bb, ctx, make_claim_fx):
    docs = [_doc(1, "expert usage coefficient of variation loss is the importance loss")]
    jsonl = _write_snapshot(tmp_path, docs)
    v = RetrievalVerifier.from_jsonl(str(jsonl))
    claim = make_claim_fx("coefficient of variation loss expert usage")
    r = v.run(claim, bb, ctx)
    assert r.status == VerifierStatus.SUPPORTED
    assert r.log_likelihood_ratio > 0


def test_verifier_degraded_when_no_lexical_match(tmp_path, bb, ctx, make_claim_fx):
    docs = [_doc(1, "completely unrelated corpus about cats and dogs")]
    jsonl = _write_snapshot(tmp_path, docs)
    v = RetrievalVerifier.from_jsonl(str(jsonl))
    claim = make_claim_fx("the CV2 identity is Var over mu squared")
    r = v.run(claim, bb, ctx)
    assert r.degraded is True


def test_hard_no_network_even_with_env_set(tmp_path, bb, ctx, monkeypatch, make_claim_fx):
    monkeypatch.setenv("JUDGE_ALLOW_NETWORK", "1")
    docs = [_doc(1, "body body body")]
    jsonl = _write_snapshot(tmp_path, docs)
    v = RetrievalVerifier.from_jsonl(str(jsonl))
    claim = make_claim_fx("body body body")
    # policy.hard_no_network is True by default on StubPolicy
    r = v.run(claim, bb, ctx)
    assert r.degraded is True
    assert "network_allowed_but_policy_denies" in (r.error or "")
