"""Abstention evaluator unit tests (deploy §TRANSPARENCY EXTENSIONS).

Verifies:
- Each enum value fires under the correct trigger (closed-enum exhaustive).
- Jinja2 template rendering returns non-empty prose for every reason.
- Precedence: calibration_missing > verifier_unavailable > budget_exhausted
  > motivated_reasoning_detected > ood_detected > structural_disagreement
  > low_effective_channels > low_self_consistency > rejection_band_posterior.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from schemas.verdict import AbstentionReason
from judge.verdict.abstention import (
    AbstentionEvaluator,
    AbstentionSignals,
    AbstentionThresholds,
)

TEMPLATE_DIR = Path(
    "/opt/dlami/nvme/codes/judge-agent/impl/config/abstention_templates"
)


@pytest.fixture
def evaluator() -> AbstentionEvaluator:
    return AbstentionEvaluator(TEMPLATE_DIR)


@pytest.fixture
def thresholds() -> AbstentionThresholds:
    return AbstentionThresholds()


@pytest.mark.unit
def test_enum_coverage_is_exhaustive(evaluator: AbstentionEvaluator) -> None:
    coverage = evaluator.list_enum_coverage()
    # Every enum value has a template.
    enum_values = {r.value for r in AbstentionReason}
    assert set(coverage.keys()) == enum_values
    assert all(coverage.values()), f"missing template(s): {coverage}"


@pytest.mark.unit
def test_calibration_missing_fires_highest_priority(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        calibration_missing=True,
        unavailable_verifier_id="retriever",
        top_label_probability=0.99,
        budget_exhausted_flag=True,
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.recommended
    assert report.reason == AbstentionReason.CALIBRATION_MISSING
    assert report.rendered and "calibration" in report.rendered.lower()


@pytest.mark.unit
def test_verifier_unavailable_fires_when_no_calibration_issue(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        unavailable_verifier_id="retriever",
        verifier_retry_attempts=3,
        verifier_last_error="timeout",
        verifier_affected_axis="grounding",
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.VERIFIER_UNAVAILABLE
    assert "retriever" in (report.rendered or "")


@pytest.mark.unit
def test_budget_exhausted_fires(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        budget_exhausted_flag=True,
        tokens_used=250_000,
        token_cap=250_000,
        wall_clock_seconds=180.0,
        wall_clock_cap_seconds=180.0,
        cost_used_usd=1.2,
        cost_cap_usd=1.2,
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.BUDGET_EXHAUSTED


@pytest.mark.unit
def test_motivated_reasoning_detected_by_probe_failure(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        mistake_injection_failed=True,
        mistake_injection_details="did not catch the planted sign flip",
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.MOTIVATED_REASONING_DETECTED


@pytest.mark.unit
def test_motivated_reasoning_detected_by_verb_logprob_gap(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        verb_logprob_gap=0.4,  # > 0.25 default
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.MOTIVATED_REASONING_DETECTED


@pytest.mark.unit
def test_ood_detected_fires_over_threshold(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(ood_score=0.7)  # threshold 0.5
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.OOD_DETECTED


@pytest.mark.unit
def test_structural_disagreement_fires_on_two_classes(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        disagreeing_classes=["symbolic", "retrieval"],
        disputed_claim_id="c3",
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.STRUCTURAL_DISAGREEMENT


@pytest.mark.unit
def test_low_effective_channels_fires_under_threshold(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        n_eff=1.5,
        active_channel_classes=["llm"],
        missing_channel_classes=["retrieval", "symbolic"],
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.LOW_EFFECTIVE_CHANNELS


@pytest.mark.unit
def test_low_self_consistency_fires_below_threshold(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        semantic_agreement=0.3,
        n_samples=16,
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.LOW_SELF_CONSISTENCY


@pytest.mark.unit
def test_rejection_band_posterior_fires_in_band(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        top_label_probability=0.55,  # between 0.41 and 0.76
        prediction_set=["Conditionally_Trustworthy", "Trustworthy"],
        dominant_component="epistemic",
    )
    report = evaluator.evaluate(signals, thresholds)
    assert report.reason == AbstentionReason.REJECTION_BAND_POSTERIOR
    assert report.rendered is not None


@pytest.mark.unit
def test_no_reason_fires_when_all_signals_healthy(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    signals = AbstentionSignals(
        top_label_probability=0.9,
        n_eff=4.0,
        ood_score=0.1,
        semantic_agreement=0.95,
    )
    report = evaluator.evaluate(signals, thresholds)
    assert not report.recommended
    assert report.reason is None
    assert report.rendered is None


@pytest.mark.unit
def test_every_template_renders_non_empty(
    evaluator: AbstentionEvaluator, thresholds: AbstentionThresholds
) -> None:
    """Exhaustive: for each enum value, contrive a signal set and ensure render."""
    signal_map = {
        AbstentionReason.CALIBRATION_MISSING: AbstentionSignals(calibration_missing=True),
        AbstentionReason.VERIFIER_UNAVAILABLE: AbstentionSignals(
            unavailable_verifier_id="retriever",
            verifier_retry_attempts=3,
            verifier_last_error="timeout",
            verifier_affected_axis="grounding",
        ),
        AbstentionReason.BUDGET_EXHAUSTED: AbstentionSignals(
            budget_exhausted_flag=True,
            tokens_used=1,
            token_cap=1,
            wall_clock_seconds=0.0,
            wall_clock_cap_seconds=0.0,
            cost_used_usd=0.0,
            cost_cap_usd=0.0,
        ),
        AbstentionReason.MOTIVATED_REASONING_DETECTED: AbstentionSignals(
            mistake_injection_failed=True,
            verb_logprob_gap=0.5,
        ),
        AbstentionReason.OOD_DETECTED: AbstentionSignals(ood_score=0.9),
        AbstentionReason.STRUCTURAL_DISAGREEMENT: AbstentionSignals(
            disagreeing_classes=["symbolic", "retrieval"],
            disputed_claim_id="c5",
        ),
        AbstentionReason.LOW_EFFECTIVE_CHANNELS: AbstentionSignals(n_eff=1.0),
        AbstentionReason.LOW_SELF_CONSISTENCY: AbstentionSignals(
            semantic_agreement=0.2, n_samples=8
        ),
        AbstentionReason.REJECTION_BAND_POSTERIOR: AbstentionSignals(
            top_label_probability=0.5,
            prediction_set=["A", "B"],
            dominant_component="semantic",
        ),
    }
    for reason, signals in signal_map.items():
        report = evaluator.evaluate(signals, thresholds)
        assert report.reason == reason, f"{reason.value} did not fire"
        assert report.rendered is not None and report.rendered.strip() != ""
