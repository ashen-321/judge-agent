"""Provenance, signing, and submission-tagging (v5 §TRUST / §TRACEABILITY)."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class DisclosureTier(str, Enum):
    SUBMITTER = "submitter"
    OPERATOR = "operator"
    AUDITOR = "auditor"


class Signature(BaseModel):
    key_id: str
    alg: Literal["ECDSA-P256"] = "ECDSA-P256"
    signature: str = Field(description="Base64-url signature over canonical verdict bytes.")
    signed_at: datetime


class RetrievalPin(BaseModel):
    snapshot_id: str
    index_hash: str


class SubmissionProvenance(BaseModel):
    """v5: every Claim carries this. Unattributed claims fail orchestrator precondition."""

    submission_id: str
    tenant_id: str
    submission_ts: datetime
    origin_hash: str = Field(
        description="SHA-256 of the untouched artifact bytes (pre-redaction side-tabled separately)."
    )


class Provenance(BaseModel):
    calibration_set_id: str
    code_version: str
    verdict_hash: str
    prev_hash: str | None = None
    signature: Signature | None = None
    retrieval: RetrievalPin | None = None
    provider_response_cache_ref: str | None = None
    pre_redaction_artifact_hash: str | None = Field(
        default=None,
        description="Auditor-tier only; redacted for operator/submitter.",
    )
    submission: SubmissionProvenance
