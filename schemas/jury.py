"""Jury construction data contract (v5 §DYNAMIC JURY CONSTRUCTION)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CaseDescriptor(BaseModel):
    """Produced by the ingestor; feeds build_jury() (pure function)."""

    artifact_type: str
    domain_tags: list[str] = Field(default_factory=list)
    declared_constraints: dict[str, Any] = Field(default_factory=dict)
    estimated_complexity: float = Field(ge=0.0, le=1.0)
    safety_criticality: float = Field(ge=0.0, le=1.0)
    novelty_weight: float = Field(ge=0.0, le=1.0, default=0.1)
    budget_tier: Literal["quick-screen", "standard", "deep"]
    adversarial_flag: bool = False


class ConstructionRationale(BaseModel):
    """v5: why this panel has this shape."""

    case_descriptor: CaseDescriptor
    triggering_rule: str
    downshifts_applied: list[str] = Field(default_factory=list)


class Jury(BaseModel):
    """Output of jury.build_jury()."""

    n_jurors: int = Field(ge=1, le=11)
    intensity: Literal[
        "single_pass", "one_round_debate", "N_round_DDCR(2)", "N_round_DDCR(3)"
    ]
    consensus_threshold: float = Field(ge=0.5, le=0.9)
    model_diversity_constraint: dict[str, Any]
    diversity_score: float = Field(ge=0.0, le=1.0)
    temperature_schedule: list[float]
    model_ids: list[str]
    model_family_counts: dict[str, int]
    actual_consensus: float | None = None
    construction_rationale: ConstructionRationale
