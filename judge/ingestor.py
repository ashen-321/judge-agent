"""Ingestor: canonicalize/sanitize the submission and stamp provenance.

Responsibilities (first step of the judge() loop; see docs/THREATS.md):
  - Canonicalize the raw artifact text (NFC unicode, LF line endings, trim).
  - Compute origin_hash = SHA-256 over the raw bytes (pre-redaction).
  - Compute a redacted artifact_hash over the canonical form used downstream.
  - Construct SubmissionProvenance that MUST be attached to every Claim.
  - Emit a CaseDescriptor that feeds jury.build_jury().

The ingestor NEVER authors claims — the decomposer does. Redaction of
PII/secrets is the contract of security/redaction.py (another cluster).
If that module is available it is called; otherwise the canonical text
passes through unchanged and no pre_redaction hash differs from the
origin hash.
"""
from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import structlog

from schemas import (
    CaseDescriptor,
    Solution,
    SubmissionProvenance,
)
from schemas.solution import ArtifactType

log = structlog.get_logger(__name__)


class IngestionError(ValueError):
    """Raised when the raw artifact cannot be canonicalized."""


@dataclass(frozen=True)
class IngestResult:
    """Bundle returned by `ingest_and_normalize`."""

    solution: Solution
    submission: SubmissionProvenance
    case: CaseDescriptor
    pre_redaction_artifact_hash: str  # stored side-tabled; auditor-only in verdict.
    canonical_text: str


def _canonicalize(raw: str) -> str:
    """NFC unicode, CRLF → LF, strip leading/trailing whitespace, collapse trailing WS."""
    if raw is None:
        raise IngestionError("raw artifact is None")
    if not isinstance(raw, str):
        raise IngestionError(f"raw artifact must be str, got {type(raw)!r}")
    text = unicodedata.normalize("NFC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Strip trailing whitespace on each line; keep internal spacing.
    lines = [ln.rstrip() for ln in text.split("\n")]
    return "\n".join(lines).strip()


def _sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _estimated_complexity(text: str, declared_constraints: dict[str, Any]) -> float:
    """Very cheap pre-decomposer estimate in [0,1].

    Uses char-length log-bucket + declared-constraint count as proxies.
    The real complexity is set by the decomposer via claim count × axis load
    in the orchestrator's CaseDescriptor refinement — this is only a seed.
    """
    n = len(text)
    # log10(n+1) bucketed so that 100 chars → 0.2, 10k → 0.6, 1M → 1.0.
    import math

    length_score = min(1.0, math.log10(n + 1) / 6.0)
    constraint_bonus = min(0.2, 0.04 * len(declared_constraints))
    return min(1.0, length_score + constraint_bonus)


def _safety_criticality(artifact_type: ArtifactType, domain_tags: list[str]) -> float:
    """Pre-screen safety criticality from declared metadata only.

    Real safety scoring comes from the risk-axis verifier; this is a jury-build
    seed. `safety_critical` / `medical` / `financial` / `legal` tags raise it.
    """
    tags = {t.lower() for t in domain_tags}
    if "safety_critical" in tags or "security" in tags:
        return 0.9
    if tags & {"medical", "clinical", "pharma", "healthcare"}:
        return 0.8
    if tags & {"financial", "legal", "regulatory"}:
        return 0.6
    if artifact_type == ArtifactType.CODE:
        return 0.3
    return 0.2


def _budget_tier(policy: Any | None) -> str:
    """Pick a jury budget tier from the policy, defaulting to 'standard'."""
    if policy is None:
        return "standard"
    tier = getattr(policy, "budget_tier", None) or (policy.get("budget_tier") if isinstance(policy, dict) else None)
    if tier in ("quick-screen", "standard", "deep"):
        return tier
    return "standard"


def _novelty_weight(policy: Any | None, domain_tags: list[str]) -> float:
    if policy is not None:
        nw = getattr(policy, "novelty_weight", None) or (policy.get("novelty_weight") if isinstance(policy, dict) else None)
        if isinstance(nw, (int, float)):
            return float(max(0.0, min(1.0, nw)))
    if "research" in {t.lower() for t in domain_tags}:
        return 0.3
    return 0.1


def ingest_and_normalize(
    raw_artifact: str,
    *,
    artifact_type: ArtifactType,
    submission_id: str,
    tenant_id: str,
    domain_tags: list[str] | None = None,
    declared_constraints: dict[str, Any] | None = None,
    source_model_stack: list[str] | None = None,
    submission_ts: datetime | None = None,
    policy: Any | None = None,
    adversarial_flag: bool = False,
    redactor: Any | None = None,
) -> IngestResult:
    """Main entry point called by the orchestrator.

    `redactor` (optional): object with `.redact(text) -> (redacted_text, pre_hash)`
    matching security/redaction.py's contract. If None, no redaction is
    applied and `pre_redaction_artifact_hash == origin_hash`.
    """
    if raw_artifact is None or raw_artifact == "":
        raise IngestionError("raw artifact is empty")
    domain_tags = list(domain_tags or [])
    declared_constraints = dict(declared_constraints or {})
    source_model_stack = list(source_model_stack or [])
    submission_ts = submission_ts or datetime.now(tz=timezone.utc)

    raw_bytes = raw_artifact.encode("utf-8")
    origin_hash = _sha256_hex(raw_bytes)
    canonical = _canonicalize(raw_artifact)

    if redactor is not None and hasattr(redactor, "redact"):
        redacted_text, pre_hash = redactor.redact(canonical)
    else:
        redacted_text, pre_hash = canonical, origin_hash

    canonical_bytes = redacted_text.encode("utf-8")
    artifact_hash = _sha256_hex(canonical_bytes)

    solution = Solution(
        artifact_type=artifact_type,
        artifact_hash=artifact_hash,
        domain_tags=domain_tags,
        declared_constraints=declared_constraints,
        source_model_stack=source_model_stack,
        raw=redacted_text,
    )

    submission = SubmissionProvenance(
        submission_id=submission_id,
        tenant_id=tenant_id,
        submission_ts=submission_ts,
        origin_hash=origin_hash,
    )

    case = CaseDescriptor(
        artifact_type=artifact_type.value,
        domain_tags=domain_tags,
        declared_constraints=declared_constraints,
        estimated_complexity=_estimated_complexity(redacted_text, declared_constraints),
        safety_criticality=_safety_criticality(artifact_type, domain_tags),
        novelty_weight=_novelty_weight(policy, domain_tags),
        budget_tier=_budget_tier(policy),
        adversarial_flag=adversarial_flag,
    )

    log.debug(
        "ingest.normalized",
        submission_id=submission_id,
        tenant_id=tenant_id,
        artifact_hash=artifact_hash,
        origin_hash=origin_hash,
        length=len(redacted_text),
    )

    return IngestResult(
        solution=solution,
        submission=submission,
        case=case,
        pre_redaction_artifact_hash=pre_hash,
        canonical_text=redacted_text,
    )
