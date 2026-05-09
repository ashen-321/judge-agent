"""Solution artifact (judge §4.3 data contract)."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class ArtifactType(str, Enum):
    PROSE = "prose"
    PROOF = "proof"
    CODE = "code"
    PLAN = "plan"
    ANALYSIS = "analysis"


class Solution(BaseModel):
    artifact_type: ArtifactType
    artifact_hash: str = Field(description="SHA-256 of the normalized artifact bytes.")
    domain_tags: list[str] = Field(default_factory=list)
    declared_constraints: dict[str, Any] = Field(default_factory=dict)
    source_model_stack: list[str] = Field(default_factory=list)
    raw: str | None = Field(default=None, description="Canonicalized artifact text.")

    @field_validator("artifact_hash")
    @classmethod
    def _hash_format(cls, v: str) -> str:
        if not (len(v) == 64 and all(c in "0123456789abcdef" for c in v)):
            raise ValueError("artifact_hash must be lowercase hex sha256 (64 chars).")
        return v
