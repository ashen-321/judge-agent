"""Verdict contract (design §4.3 + §6.6 + v5 §VERDICT OUTPUT FORMAT)."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from schemas.jury import Jury
from schemas.provenance import DisclosureTier, Provenance


# --- Core label taxonomy ---------------------------------------------------

class VerdictLabel(str, Enum):
    LIKELY_FLAWED = "Likely_Flawed"
    UNVERIFIED = "Unverified"
    CONDITIONALLY_TRUSTWORTHY = "Conditionally_Trustworthy"
    TRUSTWORTHY = "Trustworthy"


# Alias for ordinal-head convenience.
Label = VerdictLabel


# --- Abstention taxonomy (v5 §TRANSPARENCY EXTENSIONS closed enum) ---------

class AbstentionReason(str, Enum):
    REJECTION_BAND_POSTERIOR = "rejection_band_posterior"
    LOW_EFFECTIVE_CHANNELS = "low_effective_channels"
    OOD_DETECTED = "ood_detected"
    STRUCTURAL_DISAGREEMENT = "structural_disagreement"
    LOW_SELF_CONSISTENCY = "low_self_consistency"
    MOTIVATED_REASONING_DETECTED = "motivated_reasoning_detected"
    BUDGET_EXHAUSTED = "budget_exhausted"
    VERIFIER_UNAVAILABLE = "verifier_unavailable"
    CALIBRATION_MISSING = "calibration_missing"


class AbstentionReport(BaseModel):
    recommended: bool
    reason: AbstentionReason | None = None
    rendered: str | None = Field(default=None, description="Template-produced human text.")
    context: dict[str, Any] = Field(default_factory=dict)


# --- Uncertainty decomposition --------------------------------------------

class DominantUncertainty(str, Enum):
    ALEATORIC = "aleatoric"
    EPISTEMIC = "epistemic"
    SEMANTIC = "semantic"
    PERTURBATION = "perturbation"


class Confidence(BaseModel):
    score: float = Field(ge=0.0, le=1.0, description="Single headline confidence number.")
    aleatoric_approx: float = Field(ge=0.0)
    epistemic_approx: float = Field(ge=0.0)
    semantic_entropy_normalized: float = Field(ge=0.0, le=1.0)
    perturbation_stability: float = Field(ge=0.0, le=1.0)
    ood_flag: bool
    dominant_component: DominantUncertainty


# --- Axis scores ----------------------------------------------------------

class AxisScore(BaseModel):
    axis: Literal[
        "logical",
        "math",
        "grounding",
        "novelty",
        "feasibility",
        "fragility",
        "reproducibility",
        "risk",
    ]
    score: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    reliability_prior: float = Field(ge=0.0, le=1.0)
    interval: tuple[float, float] | None = None
    components: list[dict[str, Any]] = Field(default_factory=list)


# --- Rationale -----------------------------------------------------------

class LoadBearingClaim(BaseModel):
    claim_id: str
    verdict: str
    evidence_hashes: list[str] = Field(default_factory=list)
    dissent: list[dict[str, Any]] = Field(default_factory=list)


class Rationale(BaseModel):
    claim_graph_ref: str = Field(description="Evidence-ledger hash for the whole claim graph.")
    load_bearing_claims: list[LoadBearingClaim]
    prose: str = Field(description="Rendered FROM the claim tree; never authored over it.")
    dissent_log: list[dict[str, Any]] = Field(default_factory=list)


# --- Remediation & enhancements ------------------------------------------

class Remediation(BaseModel):
    claim_id: str
    issue_type: str
    suggested_fix: str
    expected_impact_on_S: float | None = None


class Enhancement(BaseModel):
    area: str
    suggestion: str
    expected_delta_S: float | None = None
    effort_estimate: str | None = None


# --- Verdict core --------------------------------------------------------

class VerdictCore(BaseModel):
    label: VerdictLabel
    label_probabilities: dict[VerdictLabel, float]
    point_estimate_S: float = Field(ge=0.0, le=1.0)
    S_lambda: float = Field(ge=0.0, le=1.0)
    interval_S: dict[str, Any]
    prediction_set_label: dict[str, Any]
    agreement_invariant: dict[str, Any]


class Verdict(BaseModel):
    """v5 §VERDICT OUTPUT FORMAT. Emitted as JSON by judge/emitter.py."""

    verdict_id: str
    verdict: VerdictCore
    confidence: Confidence
    axes: list[AxisScore]
    rationale: Rationale
    remediation: list[Remediation] = Field(default_factory=list)
    enhancements: list[Enhancement] = Field(default_factory=list)
    jury: Jury
    abstention: AbstentionReport
    provenance: Provenance
    disclosure_level: DisclosureTier
    redactions_applied: list[str] = Field(default_factory=list)

    # Raw signals (§6.6)
    signals: dict[str, Any] = Field(default_factory=dict)
    calibration_metadata: dict[str, Any] = Field(default_factory=dict)
    uncertainty_decomposition: dict[str, Any] = Field(default_factory=dict)
    faithfulness_audit: dict[str, Any] | None = None
