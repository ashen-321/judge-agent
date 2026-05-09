"""Typed Claim DAG (design §4.3)."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator

from schemas.provenance import SubmissionProvenance


class ClaimType(str, Enum):
    LOGICAL = "logical"
    MATHEMATICAL = "mathematical"
    EMPIRICAL = "empirical"
    CITATION = "citation"
    CODE = "code"
    NORMATIVE = "normative"
    PREDICTION = "prediction"
    DESCRIPTION = "description"
    NOVELTY = "novelty"
    RISK = "risk"


class ClaimStatus(str, Enum):
    PENDING = "pending"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    UNVERIFIABLE = "unverifiable"
    CONTESTED = "contested"
    SUPPORTED_WITH_CORRECTION = "supported_with_attribution_correction"


class Claim(BaseModel):
    claim_id: str = Field(description="ULID.")
    parent_id: str | None = None
    text: str
    atomic: bool = True
    type: ClaimType
    preconditions: list[str] = Field(default_factory=list)
    status: ClaimStatus = ClaimStatus.PENDING
    load_bearing: bool = False
    salience: float | None = Field(default=None, ge=0.0, le=1.0)
    # v5 §TRUST: every claim derived from the artifact carries submission
    # provenance. Claims without provenance tags MUST fail the orchestrator's
    # precondition check — no unattributed claims may reach verifiers.
    submission_provenance: SubmissionProvenance

    @field_validator("text")
    @classmethod
    def _no_empty_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Claim text must be non-empty.")
        return v


class ClaimDAG(BaseModel):
    """Ordered DAG of Claims; edges are implicit in parent_id + preconditions."""

    claims: list[Claim]

    def roots(self) -> list[Claim]:
        return [c for c in self.claims if c.parent_id is None]

    def by_id(self, cid: str) -> Claim:
        for c in self.claims:
            if c.claim_id == cid:
                return c
        raise KeyError(cid)
