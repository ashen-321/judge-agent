"""Unit tests for judge.emitter (cluster A).

Verified invariants:
  - verdict_hash = sha256(canonical_bytes + prev_hash) and chain integrity.
  - Emitter calls signer with canonical_bytes; signature placed on provenance.
  - Emitter calls disclosure_redactor exactly once; redactions_applied is stamped.
  - Auditor tier carries pre_redaction_artifact_hash; operator/submitter do not.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from judge.blackboard import Blackboard
from judge.emitter import compute_verdict_hash, emit
from judge.ingestor import IngestResult
from schemas import (
    AbstentionReason,
    AbstentionReport,
    AxisScore,
    Claim,
    ClaimDAG,
    ClaimType,
    DisclosureTier,
    Jury,
    Signature,
    Solution,
    SubmissionProvenance,
    VerifierResult,
    VerifierStatus,
)
from schemas.jury import CaseDescriptor, ConstructionRationale
from schemas.solution import ArtifactType

pytestmark = pytest.mark.unit


def _sub_prov() -> SubmissionProvenance:
    return SubmissionProvenance(
        submission_id="sub_1",
        tenant_id="tnt_1",
        submission_ts=datetime(2026, 5, 9, tzinfo=timezone.utc),
        origin_hash="0" * 64,
    )


def _claim(text: str = "claim text", load_bearing: bool = True) -> Claim:
    return Claim(
        claim_id="clm_a",
        text=text,
        type=ClaimType.LOGICAL,
        load_bearing=load_bearing,
        submission_provenance=_sub_prov(),
    )


def _solution() -> Solution:
    return Solution(
        artifact_type=ArtifactType.PROSE,
        artifact_hash="a" * 64,
        domain_tags=[],
        raw="hi",
    )


def _ingest() -> IngestResult:
    return IngestResult(
        solution=_solution(),
        submission=_sub_prov(),
        case=_case_descriptor(),
        pre_redaction_artifact_hash="deadbeef" * 8,
        canonical_text="hi",
    )


def _case_descriptor() -> CaseDescriptor:
    return CaseDescriptor(
        artifact_type="prose",
        domain_tags=[],
        declared_constraints={},
        estimated_complexity=0.1,
        safety_criticality=0.1,
        novelty_weight=0.1,
        budget_tier="standard",
        adversarial_flag=False,
    )


def _jury() -> Jury:
    return Jury(
        n_jurors=1,
        intensity="single_pass",
        consensus_threshold=0.5,
        model_diversity_constraint={"min_families": 1},
        diversity_score=1.0,
        temperature_schedule=[0.0],
        model_ids=["m_test"],
        model_family_counts={"test": 1},
        construction_rationale=ConstructionRationale(
            case_descriptor=_case_descriptor(),
            triggering_rule="low_complexity",
        ),
    )


def _abstention() -> AbstentionReport:
    return AbstentionReport(recommended=False, reason=None)


def _ctx(
    *,
    calibration_set_id: str = "cal_v1",
    policy_id: str = "default",
    disclosure_tier: str = "operator",
):
    return SimpleNamespace(
        code_version="0.5.0",
        policy=SimpleNamespace(
            calibration_set_id=calibration_set_id,
            policy_id=policy_id,
            disclosure_tier=disclosure_tier,
        ),
    )


def _blackboard() -> Blackboard:
    dag = ClaimDAG(claims=[_claim()])
    bb = Blackboard(solution=_solution(), dag=dag)
    # one supporting verifier result (so emitter's load-bearing prose has content)
    bb.add_verifier_result(
        VerifierResult(
            verifier_id="stub_v",
            verifier_version="1",
            claim_id="clm_a",
            status=VerifierStatus.SUPPORTED,
            log_likelihood_ratio=1.2,
            evidence_refs=["ev_1"],
            elapsed_ms=1,
            reliability_prior=0.8,
        )
    )
    return bb


# -----------------------------------------------------------------------------
# Hash chain
# -----------------------------------------------------------------------------
def test_verdict_hash_chain_first_verdict():
    bb = _blackboard()
    v = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(),
        idempotency_key="idem_1",
        prev_hash=None,
    )
    # first verdict: prev_hash is None.
    assert v.provenance.prev_hash is None
    assert len(v.provenance.verdict_hash) == 64
    # int( ...,16 ) is a cheap hex-integer validator.
    int(v.provenance.verdict_hash, 16)


def test_verdict_hash_chain_second_verdict_includes_prev():
    bb = _blackboard()
    v1 = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(),
        idempotency_key="idem_1",
        prev_hash=None,
    )
    v2 = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(),
        idempotency_key="idem_2",
        prev_hash=v1.provenance.verdict_hash,
    )
    assert v2.provenance.prev_hash == v1.provenance.verdict_hash
    assert v2.provenance.verdict_hash != v1.provenance.verdict_hash


def test_compute_verdict_hash_is_deterministic():
    payload = b'{"a":1}'
    h1 = compute_verdict_hash(payload, None)
    h2 = compute_verdict_hash(payload, None)
    assert h1 == h2
    # prev-hash changes the digest.
    h3 = compute_verdict_hash(payload, "abc")
    assert h3 != h1
    # compared against expected sha256
    expected = hashlib.sha256(payload).hexdigest()
    assert h1 == expected


# -----------------------------------------------------------------------------
# Signing
# -----------------------------------------------------------------------------
def test_emitter_calls_signer_and_stamps_signature():
    signer = MagicMock()
    signer.sign.return_value = Signature(
        key_id="kms-key-1",
        alg="ECDSA-P256",
        signature="BASE64URL==",
        signed_at=datetime(2026, 5, 9, tzinfo=timezone.utc),
    )
    bb = _blackboard()
    v = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(),
        idempotency_key="idem_s",
        signer=signer,
    )
    assert signer.sign.call_count == 1
    (canonical_arg,), _kwargs = signer.sign.call_args
    # canonical bytes must be valid JSON, sorted, no whitespace.
    assert isinstance(canonical_arg, (bytes, bytearray))
    parsed = json.loads(canonical_arg.decode("utf-8"))
    assert parsed["provenance"]["verdict_hash"] == "<pending>"
    assert parsed["provenance"]["signature"] is None
    # Signature stamped on verdict.provenance.
    assert v.provenance.signature is not None
    assert v.provenance.signature.key_id == "kms-key-1"


# -----------------------------------------------------------------------------
# Disclosure
# -----------------------------------------------------------------------------
def test_emitter_applies_disclosure_for_operator_tier():
    def fake_apply(verdict, tier):
        # operator tier hides pre_redaction_artifact_hash & dissent_log.
        verdict.provenance.pre_redaction_artifact_hash = None
        return verdict, [
            "provenance.pre_redaction_artifact_hash",
            "rationale.dissent_log",
        ]

    redactor = MagicMock()
    redactor.apply.side_effect = fake_apply
    bb = _blackboard()
    v = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(disclosure_tier="operator"),
        idempotency_key="idem_d",
        disclosure_redactor=redactor,
    )
    assert redactor.apply.call_count == 1
    assert v.disclosure_level == DisclosureTier.OPERATOR
    assert "provenance.pre_redaction_artifact_hash" in v.redactions_applied
    assert v.provenance.pre_redaction_artifact_hash is None


def test_auditor_tier_carries_pre_redaction_hash():
    bb = _blackboard()
    v = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(disclosure_tier="auditor"),
        idempotency_key="idem_a",
    )
    assert v.disclosure_level == DisclosureTier.AUDITOR
    assert v.provenance.pre_redaction_artifact_hash == "deadbeef" * 8


def test_submitter_tier_no_pre_redaction_hash_by_default():
    bb = _blackboard()
    v = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(disclosure_tier="submitter"),
        idempotency_key="idem_sb",
    )
    assert v.disclosure_level == DisclosureTier.SUBMITTER
    assert v.provenance.pre_redaction_artifact_hash is None


# -----------------------------------------------------------------------------
# Audit log
# -----------------------------------------------------------------------------
def test_emitter_appends_to_audit_log():
    audit = MagicMock()
    bb = _blackboard()
    emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(),
        idempotency_key="idem_al",
        audit_log=audit,
    )
    assert audit.append.call_count == 1


# -----------------------------------------------------------------------------
# Budget-exhausted degenerate emit
# -----------------------------------------------------------------------------
def test_emitter_accepts_budget_exhausted_abstention():
    bb = _blackboard()
    abstention = AbstentionReport(recommended=True, reason=AbstentionReason.BUDGET_EXHAUSTED)
    v = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=abstention,
        rationale=None,
        jury=_jury(),
        ctx=_ctx(),
        idempotency_key="idem_be",
    )
    assert v.abstention.reason == AbstentionReason.BUDGET_EXHAUSTED
    assert v.abstention.recommended is True


# -----------------------------------------------------------------------------
# Submission provenance stamping
# -----------------------------------------------------------------------------
def test_emitter_inlines_submission_provenance_on_provenance():
    bb = _blackboard()
    v = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(),
        idempotency_key="idem_sp",
    )
    assert v.provenance.submission.submission_id == "sub_1"
    assert v.provenance.submission.tenant_id == "tnt_1"
    assert v.provenance.submission.origin_hash == "0" * 64


def test_axis_scores_are_preserved():
    axis = AxisScore(
        axis="logical",
        score=0.7,
        uncertainty=0.1,
        reliability_prior=0.9,
    )
    bb = _blackboard()
    v = emit(
        ingest=_ingest(),
        dag=bb.dag,
        blackboard=bb,
        axis_scores=[axis],
        verdict_core=None,
        abstention=_abstention(),
        rationale=None,
        jury=_jury(),
        ctx=_ctx(),
        idempotency_key="idem_ax",
    )
    assert len(v.axes) == 1
    assert v.axes[0].axis == "logical"
