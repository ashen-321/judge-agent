"""Calibration subsystem (design §6.1, §6.7, §A.3, v5 §CALIBRATION PIPELINE).

The :class:`CalibrationArtifact` is the single shared container across
clusters. Every numeric threshold in the decision path (hard gates,
tau_reject, tau_accept, sem_ent_abstain, NLI tau_ent, reliability priors,
conformal q_hat) is LEARNED on the calibration set and shipped inside this
artifact keyed by ``calibration_set_id``. Consumers verify the KMS signature
before load; a mismatch is a hard abort (deploy §CORE BEHAVIORS 2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import numpy as np

__all__ = [
    "AggregatorKind",
    "CalibrationArtifact",
    "ConformalQuantileTable",
    "ThresholdBundle",
    "ReliabilityPriors",
]


AggregatorKind = Literal["ess", "dawid_skene"]


@dataclass(frozen=True)
class ThresholdBundle:
    """Learned thresholds applied in the verdict decision path.

    All thresholds below are learned on the calibration split by
    cost-weighted selective risk. No magic numbers in verifier/verdict
    code: every consumer reads these values from the loaded
    :class:`CalibrationArtifact`.
    """

    tau_reject: float
    tau_accept: float
    gate_logical: float
    gate_math: float
    gate_risk: float
    sem_ent_abstain: float
    nli_tau_ent: float
    # Per §A.7 / §C.9 operational thresholds
    n_eff_floor: float = 2.0
    ood_mahalanobis_threshold: float = 0.5
    low_self_consistency_threshold: float = 0.4


@dataclass(frozen=True)
class ReliabilityPriors:
    """Per-source-type reliability priors (design §2.6).

    Seeded from prior literature, then re-estimated on the calibration
    set as held-out precision-of-attribution per source type.
    """

    peer_reviewed: float = 0.85
    preprint: float = 0.65
    blog: float = 0.40
    tool_verified: float = 0.95
    internal: float = 0.70

    def as_dict(self) -> dict[str, float]:
        return {
            "peer_reviewed": self.peer_reviewed,
            "preprint": self.preprint,
            "blog": self.blog,
            "tool_verified": self.tool_verified,
            "internal": self.internal,
        }


@dataclass(frozen=True)
class ConformalQuantileTable:
    """Quantile tables keyed by alpha for both regression-CP and APS/RAPS.

    Populated at calibration time (§A.3 step 4 / 5) and pinned to the
    artifact. Consumers (verdict/conformal.py, verdict/abstention.py,
    uncertainty/semantic_entropy.py) never compute q_hat at inference.
    """

    # alpha (e.g. 0.05, 0.10, 0.15, 0.20) -> q_hat
    regression_q_hat: dict[float, float]
    # alpha -> APS q_hat; RAPS regularized with k_reg
    aps_q_hat: dict[float, float]
    raps_q_hat: dict[float, float]
    raps_k_reg: int = 1
    n_calibration: int = 0


@dataclass
class CalibrationArtifact:
    """v5 §CALIBRATION PIPELINE bundle.

    Every consumer (aggregator, verdict head, uncertainty, explainer)
    reads thresholds and fitted parameters from THIS object — never from
    defaults baked into code.

    The ``calibration_set_id = sha256(inputs + code_version)`` binding
    means a change in inputs or code mints a new id; artifacts are
    immutable once signed.
    """

    calibration_set_id: str
    code_version: str
    aggregator_kind: AggregatorKind = "ess"

    # Fitted ordinal-head state: expected to be a numpy-serializable dict
    # produced by verdict/ordinal_head.py::OrdinalHead.state_dict(). This
    # module does not introspect the contents; it only round-trips the
    # bytes for signature/verification.
    ordinal_head_state: dict[str, Any] = field(default_factory=dict)

    thresholds: ThresholdBundle = field(
        default_factory=lambda: ThresholdBundle(
            tau_reject=0.3,
            tau_accept=0.7,
            gate_logical=0.3,
            gate_math=0.3,
            gate_risk=0.3,
            sem_ent_abstain=0.5,
            nli_tau_ent=0.5,
        )
    )
    reliability_priors: ReliabilityPriors = field(default_factory=ReliabilityPriors)
    conformal_q_hat: ConformalQuantileTable = field(
        default_factory=lambda: ConformalQuantileTable({}, {}, {})
    )

    # NLI pinning. Revision mismatch at inference is a hard abort (§C.9.4).
    nli_revision: str = ""
    nli_model_id: str = "microsoft/deberta-v3-large-mnli"

    # Fitted DS params (aggregator/dawid_skene.py::DawidSkene.state_dict()).
    # Empty dict when aggregator_kind == "ess".
    dawid_skene_state: dict[str, Any] = field(default_factory=dict)

    # Post-fit regression-CP calibration errors (per alpha).
    reg_cp_coverage: dict[float, float] = field(default_factory=dict)
    aps_coverage: dict[float, float] = field(default_factory=dict)

    # Metadata (size, split indices, fit timestamps, release-gate report).
    metadata: dict[str, Any] = field(default_factory=dict)

    # Feature schema hash. Must match verdict/ordinal_head.py::featurize.__schema__
    # at inference; mismatch is a hard abort.
    feature_schema_hash: str = ""

    # Centroid + covariance for OOD Mahalanobis distance on input embeddings
    # (§6.8). None until stage-4+ populates.
    ood_centroid: np.ndarray | None = None
    ood_precision: np.ndarray | None = None

    # Channel correlation matrix for ESS scaling (§2.4). Used by the
    # aggregator; shape (k, k).
    channel_correlation: np.ndarray | None = None

    # KMS signature over the canonical bytes of everything above.
    signature_bytes: bytes = b""
    signed_at: datetime | None = None
    signing_key_id: str = ""

    def is_signed(self) -> bool:
        return bool(self.signature_bytes) and bool(self.signing_key_id)
