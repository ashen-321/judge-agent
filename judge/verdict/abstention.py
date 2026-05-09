"""Abstention detection + Jinja2 rendering (deploy §TRANSPARENCY EXTENSIONS).

The enum `AbstentionReason` in `schemas/verdict.py` is the closed
taxonomy. This module contains the detection logic and renders the
human-facing `rendered` string from `config/abstention_templates/*.j2`.

Detection precedence (first-match wins):
1. calibration_missing
2. verifier_unavailable
3. budget_exhausted
4. motivated_reasoning_detected
5. ood_detected
6. structural_disagreement
7. low_effective_channels
8. low_self_consistency
9. rejection_band_posterior

This ordering fires the most load-bearing reason first (a missing
calibration artifact is a harder error than a rejection-band posterior),
while still flagging detected motivated reasoning before downstream
signals that could be explained by it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from schemas.verdict import AbstentionReason, AbstentionReport


@dataclass
class AbstentionThresholds:
    """Learned thresholds from the calibration artifact.

    All values here are seeds; production loads them from the artifact.
    """

    tau_reject: float = 0.41  # seed only; learned value loaded from calibration artifact
    tau_accept: float = 0.76  # seed only; learned value loaded from calibration artifact
    n_eff_min: float = 2.0  # seed only; learned value loaded from calibration artifact
    ood_threshold: float = 0.5  # seed only; learned value loaded from calibration artifact
    self_consistency_min: float = 0.4  # seed only; learned value loaded from calibration artifact
    verb_logprob_gap_max: float = 0.25  # seed only; learned value loaded from calibration artifact
    semantic_entropy_abstain: float = 0.5  # seed only; learned value loaded from calibration artifact


@dataclass
class AbstentionSignals:
    """All the signals the evaluator reads.

    Each field may be `None` when the corresponding verifier was not
    run or the signal was not produced; the evaluator treats absence
    as "this reason cannot fire".
    """

    # Posterior top-label probability.
    top_label_probability: float | None = None
    # Ordinal labels in the APS prediction set (for rejection-band rendering).
    prediction_set: list[str] | None = None
    # Effective independent channel count.
    n_eff: float | None = None
    active_channel_classes: list[str] = field(default_factory=list)
    missing_channel_classes: list[str] = field(default_factory=list)
    # OOD signal (Mahalanobis or energy score).
    ood_score: float | None = None
    # Structural disagreement:
    #   disagreeing_classes: >= 2 of {symbolic, retrieval, llm, sandbox}
    #   disputed_claim_id: str
    disagreeing_classes: list[str] | None = None
    disputed_claim_id: str | None = None
    # Self-consistency (fraction of semantic clusters agreeing).
    semantic_agreement: float | None = None
    n_samples: int | None = None
    # Motivated-reasoning probes.
    mistake_injection_failed: bool = False
    mistake_injection_details: str | None = None
    verb_logprob_gap: float | None = None
    # Budget state.
    tokens_used: int | None = None
    token_cap: int | None = None
    wall_clock_seconds: float | None = None
    wall_clock_cap_seconds: float | None = None
    cost_used_usd: float | None = None
    cost_cap_usd: float | None = None
    budget_exhausted_flag: bool = False
    # Verifier availability.
    unavailable_verifier_id: str | None = None
    verifier_retry_attempts: int | None = None
    verifier_last_error: str | None = None
    verifier_affected_axis: str | None = None
    # Calibration availability.
    calibration_missing: bool = False
    # Dominant uncertainty component (optional, for rendering).
    dominant_component: str | None = None


class AbstentionEvaluator:
    """Detect + render an abstention per the closed enum taxonomy."""

    _TEMPLATE_FILENAMES = {
        AbstentionReason.REJECTION_BAND_POSTERIOR: "rejection_band_posterior.j2",
        AbstentionReason.LOW_EFFECTIVE_CHANNELS: "low_effective_channels.j2",
        AbstentionReason.OOD_DETECTED: "ood_detected.j2",
        AbstentionReason.STRUCTURAL_DISAGREEMENT: "structural_disagreement.j2",
        AbstentionReason.LOW_SELF_CONSISTENCY: "low_self_consistency.j2",
        AbstentionReason.MOTIVATED_REASONING_DETECTED: "motivated_reasoning_detected.j2",
        AbstentionReason.BUDGET_EXHAUSTED: "budget_exhausted.j2",
        AbstentionReason.VERIFIER_UNAVAILABLE: "verifier_unavailable.j2",
        AbstentionReason.CALIBRATION_MISSING: "calibration_missing.j2",
    }

    def __init__(self, templates_dir: str | Path) -> None:
        self.templates_dir = Path(templates_dir)
        if not self.templates_dir.exists():
            raise FileNotFoundError(f"templates_dir not found: {templates_dir}")
        self._env = Environment(
            loader=FileSystemLoader(str(self.templates_dir)),
            autoescape=select_autoescape(
                enabled_extensions=(), default_for_string=False
            ),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )

    # ------------------------------------------------------------------ #
    # Detection
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        signals: AbstentionSignals,
        thresholds: AbstentionThresholds,
    ) -> AbstentionReport:
        """Return an `AbstentionReport` with `recommended`, `reason`, `rendered`.

        Precedence order: calibration_missing > verifier_unavailable >
        budget_exhausted > motivated_reasoning_detected > ood_detected >
        structural_disagreement > low_effective_channels >
        low_self_consistency > rejection_band_posterior.
        """
        ctx: dict[str, Any] = {}
        reason: AbstentionReason | None = None

        if signals.calibration_missing:
            reason = AbstentionReason.CALIBRATION_MISSING
        elif signals.unavailable_verifier_id is not None:
            reason = AbstentionReason.VERIFIER_UNAVAILABLE
            ctx = {
                "verifier_id": signals.unavailable_verifier_id,
                "retry_attempts": signals.verifier_retry_attempts or 0,
                "last_error": signals.verifier_last_error or "unknown",
                "affected_axis": signals.verifier_affected_axis or "unknown",
            }
        elif signals.budget_exhausted_flag:
            reason = AbstentionReason.BUDGET_EXHAUSTED
            ctx = {
                "tokens_used": signals.tokens_used or 0,
                "token_cap": signals.token_cap or 0,
                "wall_clock_seconds": signals.wall_clock_seconds or 0.0,
                "wall_clock_cap_seconds": signals.wall_clock_cap_seconds or 0.0,
                "cost_used_usd": signals.cost_used_usd or 0.0,
                "cost_cap_usd": signals.cost_cap_usd or 0.0,
            }
        elif signals.mistake_injection_failed or (
            signals.verb_logprob_gap is not None
            and signals.verb_logprob_gap > thresholds.verb_logprob_gap_max
        ):
            reason = AbstentionReason.MOTIVATED_REASONING_DETECTED
            ctx = {
                "mistake_injection_failed": signals.mistake_injection_failed,
                "mistake_injection_details": signals.mistake_injection_details,
                "verb_logprob_gap": signals.verb_logprob_gap
                if signals.verb_logprob_gap is not None
                else 0.0,
                "verb_logprob_gap_threshold": thresholds.verb_logprob_gap_max,
            }
        elif (
            signals.ood_score is not None
            and signals.ood_score > thresholds.ood_threshold
        ):
            reason = AbstentionReason.OOD_DETECTED
            ctx = {
                "ood_score": signals.ood_score,
                "ood_threshold": thresholds.ood_threshold,
            }
        elif (
            signals.disagreeing_classes is not None
            and len(signals.disagreeing_classes) >= 2
            and signals.disputed_claim_id is not None
        ):
            reason = AbstentionReason.STRUCTURAL_DISAGREEMENT
            ctx = {
                "disagreeing_classes": signals.disagreeing_classes,
                "disputed_claim_id": signals.disputed_claim_id,
            }
        elif (
            signals.n_eff is not None and signals.n_eff < thresholds.n_eff_min
        ):
            reason = AbstentionReason.LOW_EFFECTIVE_CHANNELS
            ctx = {
                "n_eff": signals.n_eff,
                "n_eff_threshold": thresholds.n_eff_min,
                "active_channel_classes": signals.active_channel_classes,
                "missing_channel_classes": signals.missing_channel_classes,
            }
        elif (
            signals.semantic_agreement is not None
            and signals.semantic_agreement < thresholds.self_consistency_min
        ):
            reason = AbstentionReason.LOW_SELF_CONSISTENCY
            ctx = {
                "semantic_agreement": signals.semantic_agreement,
                "self_consistency_threshold": thresholds.self_consistency_min,
                "n_samples": signals.n_samples or 0,
            }
        elif (
            signals.top_label_probability is not None
            and thresholds.tau_reject
            < signals.top_label_probability
            < thresholds.tau_accept
        ):
            reason = AbstentionReason.REJECTION_BAND_POSTERIOR
            ctx = {
                "top_label_probability": signals.top_label_probability,
                "tau_reject": thresholds.tau_reject,
                "tau_accept": thresholds.tau_accept,
                "prediction_set": signals.prediction_set or [],
                "dominant_component": signals.dominant_component,
            }

        if reason is None:
            return AbstentionReport(
                recommended=False, reason=None, rendered=None, context={}
            )

        rendered = self._render(reason, ctx)
        return AbstentionReport(
            recommended=True,
            reason=reason,
            rendered=rendered,
            context=ctx,
        )

    def _render(self, reason: AbstentionReason, ctx: dict[str, Any]) -> str:
        name = self._TEMPLATE_FILENAMES[reason]
        template = self._env.get_template(name)
        return template.render(**ctx).strip()

    def list_enum_coverage(self) -> dict[str, bool]:
        """Report which enum values have templates on disk."""
        out: dict[str, bool] = {}
        for reason, fname in self._TEMPLATE_FILENAMES.items():
            out[reason.value] = (self.templates_dir / fname).exists()
        return out
