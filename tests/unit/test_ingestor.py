"""Unit tests for judge.ingestor (cluster A).

Preconditions verified:
  - SubmissionProvenance is attached to every ingest result.
  - origin_hash is sha256 of the RAW bytes, not the canonicalized text.
  - artifact_hash on the emitted Solution matches the redacted/canonicalized text.
  - CaseDescriptor carries safety_criticality and budget_tier per policy.
  - Empty / None artifacts raise IngestionError.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

import pytest

from judge.ingestor import IngestionError, ingest_and_normalize
from schemas.solution import ArtifactType

pytestmark = pytest.mark.unit


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def test_submission_provenance_attached():
    ts = datetime(2026, 5, 9, tzinfo=timezone.utc)
    out = ingest_and_normalize(
        "Hello world",
        artifact_type=ArtifactType.PROSE,
        submission_id="sub_001",
        tenant_id="tenant_demo",
        submission_ts=ts,
    )
    assert out.submission.submission_id == "sub_001"
    assert out.submission.tenant_id == "tenant_demo"
    assert out.submission.origin_hash == _sha256("Hello world")
    assert out.submission.submission_ts == ts


def test_origin_hash_is_over_raw_bytes_not_canonical():
    raw = "  Hello\r\n  world \r\n  "
    out = ingest_and_normalize(
        raw,
        artifact_type=ArtifactType.PROSE,
        submission_id="s1",
        tenant_id="t1",
    )
    assert out.submission.origin_hash == _sha256(raw)
    # Canonicalization collapses line endings and trims trailing WS.
    assert "\r" not in out.canonical_text
    # Artifact_hash should be over the canonical form.
    assert out.solution.artifact_hash == _sha256(out.canonical_text)


def test_case_descriptor_reflects_safety_tag():
    out = ingest_and_normalize(
        "Medical dosing plan for patient X.",
        artifact_type=ArtifactType.PLAN,
        submission_id="s1",
        tenant_id="t1",
        domain_tags=["medical"],
    )
    assert out.case.safety_criticality >= 0.7
    assert out.case.budget_tier == "standard"
    assert out.case.artifact_type == ArtifactType.PLAN.value


def test_empty_artifact_raises():
    with pytest.raises(IngestionError):
        ingest_and_normalize(
            "",
            artifact_type=ArtifactType.PROSE,
            submission_id="s1",
            tenant_id="t1",
        )


def test_none_artifact_raises():
    with pytest.raises(IngestionError):
        ingest_and_normalize(
            None,  # type: ignore[arg-type]
            artifact_type=ArtifactType.PROSE,
            submission_id="s1",
            tenant_id="t1",
        )


class _StubRedactor:
    def __init__(self, *, redacted: str, pre_hash: str):
        self._redacted = redacted
        self._pre_hash = pre_hash

    def redact(self, text: str) -> tuple[str, str]:
        return self._redacted, self._pre_hash


def test_redactor_hook_used_when_present():
    raw = "secret=abc123 body of artifact"
    redactor = _StubRedactor(
        redacted="secret=[REDACTED] body of artifact",
        pre_hash="cafebabe" * 8,
    )
    out = ingest_and_normalize(
        raw,
        artifact_type=ArtifactType.PROSE,
        submission_id="s1",
        tenant_id="t1",
        redactor=redactor,
    )
    assert out.pre_redaction_artifact_hash == "cafebabe" * 8
    assert "[REDACTED]" in out.canonical_text
    assert out.solution.artifact_hash == _sha256("secret=[REDACTED] body of artifact")


@dataclass
class _PolicyLike:
    budget_tier: str = "deep"
    novelty_weight: float = 0.4


def test_policy_knobs_propagate_to_case_descriptor():
    out = ingest_and_normalize(
        "ordinary artifact",
        artifact_type=ArtifactType.PROSE,
        submission_id="s1",
        tenant_id="t1",
        policy=_PolicyLike(),
        domain_tags=["research"],
    )
    assert out.case.budget_tier == "deep"
    assert out.case.novelty_weight == pytest.approx(0.4)
    assert out.case.adversarial_flag is False


def test_adversarial_flag_carried_to_case_descriptor():
    out = ingest_and_normalize(
        "ordinary",
        artifact_type=ArtifactType.PROSE,
        submission_id="s1",
        tenant_id="t1",
        adversarial_flag=True,
    )
    assert out.case.adversarial_flag is True
