"""Evidence and VerifierResult contracts (§4.3)."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class EvidenceSourceType(str, Enum):
    PEER_REVIEWED = "peer_reviewed"
    PREPRINT = "preprint"
    BLOG = "blog"
    TOOL_VERIFIED = "tool_verified"
    INTERNAL = "internal"


class Evidence(BaseModel):
    evidence_id: str
    source_uri: str
    source_type: EvidenceSourceType
    reliability_prior: float = Field(ge=0.0, le=1.0)
    content_hash: str
    locator: str | None = None
    quoted_snippet: str | None = None
    verbatim_verified: bool = False
    verification_method: str | None = None
    archive_uri: str | None = None


class VerifierStatus(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    UNVERIFIABLE = "unverifiable"
    CONTESTED = "contested"


class VerifierResult(BaseModel):
    verifier_id: str
    verifier_version: str
    claim_id: str
    status: VerifierStatus
    log_likelihood_ratio: float = Field(
        description="Pre-softcap log-LR; post-softcap in aggregator."
    )
    evidence_refs: list[str] = Field(default_factory=list)
    elapsed_ms: int
    cost_tokens: int = 0
    cost_usd: float = 0.0
    reliability_prior: float = Field(
        ge=0.0,
        le=1.0,
        description="Learned per source-type on the calibration split; versioned with calibration_set_id.",
    )
    degraded: bool = False
    error: str | None = None
