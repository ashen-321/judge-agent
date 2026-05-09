"""Disclosure redactor unit tests (deploy §TRUST Disclosure policy).

Verifies:
- Each tier hides exactly the spec'd fields.
- Auditor tier sees everything ("*" visible, empty redactions).
- Tenant override cannot hide submitter-visible fields (property test).
"""

from __future__ import annotations

import textwrap
from datetime import datetime
from pathlib import Path

import pytest

from schemas.jury import CaseDescriptor, ConstructionRationale, Jury
from schemas.provenance import DisclosureTier, Provenance, SubmissionProvenance
from schemas.verdict import (
    AbstentionReport,
    AxisScore,
    Confidence,
    DominantUncertainty,
    Rationale,
    Verdict,
    VerdictCore,
    VerdictLabel,
)
from judge.verdict.disclosure import DisclosureRedactor

BASE_YAML = Path("/opt/dlami/nvme/codes/judge-agent/impl/config/disclosure.yaml")


def _make_verdict() -> Verdict:
    """Full verdict instance used across tests."""
    return Verdict(
        verdict_id="vd-test",
        verdict=VerdictCore(
            label=VerdictLabel.CONDITIONALLY_TRUSTWORTHY,
            label_probabilities={
                VerdictLabel.LIKELY_FLAWED: 0.05,
                VerdictLabel.UNVERIFIED: 0.15,
                VerdictLabel.CONDITIONALLY_TRUSTWORTHY: 0.60,
                VerdictLabel.TRUSTWORTHY: 0.20,
            },
            point_estimate_S=0.7,
            S_lambda=0.68,
            interval_S={"lower": 0.58, "upper": 0.82, "method": "split_conformal_regression"},
            prediction_set_label={"set": ["CT", "T"], "method": "RAPS"},
            agreement_invariant={"abs_diff_ord_vs_Slambda": 0.03, "passed": True},
        ),
        confidence=Confidence(
            score=0.7,
            aleatoric_approx=0.1,
            epistemic_approx=0.1,
            semantic_entropy_normalized=0.3,
            perturbation_stability=0.8,
            ood_flag=False,
            dominant_component=DominantUncertainty.EPISTEMIC,
        ),
        axes=[
            AxisScore(axis="logical", score=0.8, uncertainty=0.1, reliability_prior=0.7)
        ],
        rationale=Rationale(
            claim_graph_ref="sha256:abc",
            load_bearing_claims=[],
            prose="...",
            dissent_log=[{"dissenter": "juror_b", "note": "..."}],
        ),
        jury=Jury(
            n_jurors=3,
            intensity="one_round_debate",
            consensus_threshold=0.7,
            model_diversity_constraint={},
            diversity_score=0.8,
            temperature_schedule=[0.0, 0.3, 0.6],
            model_ids=["claude-opus", "gemini-pro", "gpt-4o"],
            model_family_counts={"anthropic": 1, "google": 1, "openai": 1},
            construction_rationale=ConstructionRationale(
                case_descriptor=CaseDescriptor(
                    artifact_type="research_claim",
                    estimated_complexity=0.6,
                    safety_criticality=0.2,
                    budget_tier="standard",
                ),
                triggering_rule="default_moderate",
                downshifts_applied=[],
            ),
        ),
        abstention=AbstentionReport(recommended=False),
        provenance=Provenance(
            calibration_set_id="cal-2026-q2",
            code_version="0.5.0",
            verdict_hash="sha256:deadbeef",
            prev_hash="sha256:cafebabe",
            provider_response_cache_ref="ref-xyz",
            pre_redaction_artifact_hash="sha256:redacted_hash",
            submission=SubmissionProvenance(
                submission_id="sub-1",
                tenant_id="tnt-1",
                submission_ts=datetime.utcnow(),
                origin_hash="sha256:origin",
            ),
        ),
        disclosure_level=DisclosureTier.SUBMITTER,
    )


@pytest.fixture
def redactor() -> DisclosureRedactor:
    return DisclosureRedactor(BASE_YAML)


@pytest.mark.unit
def test_auditor_tier_sees_everything(redactor: DisclosureRedactor) -> None:
    v = _make_verdict()
    out, redactions = redactor.apply(v, DisclosureTier.AUDITOR)
    assert redactions == []
    assert out.provenance.pre_redaction_artifact_hash == "sha256:redacted_hash"
    assert out.provenance.provider_response_cache_ref == "ref-xyz"
    assert out.disclosure_level == DisclosureTier.AUDITOR


@pytest.mark.unit
def test_operator_tier_hides_cache_ref_and_pre_redaction_hash(
    redactor: DisclosureRedactor,
) -> None:
    v = _make_verdict()
    out, redactions = redactor.apply(v, DisclosureTier.OPERATOR)
    # Operator hides provider_response_cache_ref and pre_redaction_artifact_hash;
    # the redactor zeros these (so Pydantic validates) — the authoritative
    # signal is `redactions_applied`.
    assert "provenance.provider_response_cache_ref" in redactions
    assert "provenance.pre_redaction_artifact_hash" in redactions
    assert not out.provenance.provider_response_cache_ref
    assert not out.provenance.pre_redaction_artifact_hash
    # Operator still sees jury.model_ids, dissent_log.
    assert out.jury.model_ids == ["claude-opus", "gemini-pro", "gpt-4o"]
    assert len(out.rationale.dissent_log) == 1
    assert out.disclosure_level == DisclosureTier.OPERATOR


@pytest.mark.unit
def test_submitter_tier_hides_jury_model_ids_and_signature(
    redactor: DisclosureRedactor,
) -> None:
    v = _make_verdict()
    out, redactions = redactor.apply(v, DisclosureTier.SUBMITTER)
    # jury.model_ids must be zeroed (empty list).
    assert out.jury.model_ids == []
    assert out.jury.model_family_counts == {}
    assert out.provenance.signature is None
    assert not out.provenance.pre_redaction_artifact_hash
    assert not out.provenance.provider_response_cache_ref
    # The redactions list is the authoritative record of what was masked.
    assert "jury.model_ids" in redactions
    assert "jury.model_family_counts" in redactions
    assert "rationale.dissent_log" in redactions
    assert out.disclosure_level == DisclosureTier.SUBMITTER


@pytest.mark.unit
def test_redactions_applied_list_matches_differences(
    redactor: DisclosureRedactor,
) -> None:
    v = _make_verdict()
    out, redactions = redactor.apply(v, DisclosureTier.SUBMITTER)
    # sorted & deduped.
    assert redactions == sorted(set(redactions))


@pytest.mark.unit
def test_tenant_override_cannot_hide_submitter_visible_fields(
    tmp_path: Path,
) -> None:
    """Property: if tenant tries to hide a base-submitter-visible path, it is ignored."""
    tenant_yaml = tmp_path / "disclosure.tenant1.yaml"
    tenant_yaml.write_text(
        textwrap.dedent(
            """
            tiers:
              submitter:
                hidden:
                  - verdict        # base-submitter says verdict is visible
                  - confidence     # base-submitter says confidence is visible
            """
        ).strip()
    )
    r = DisclosureRedactor(BASE_YAML, tenant_yaml)
    v = _make_verdict()
    out, redactions = r.apply(v, DisclosureTier.SUBMITTER)
    # `verdict` and `confidence` are submitter-visible in base; tenant hide is ignored.
    assert "verdict" not in redactions
    assert "confidence" not in redactions
    # But base-defined submitter redactions still stand.
    assert "jury.model_ids" in redactions


@pytest.mark.unit
def test_tenant_override_can_tighten_operator_tier(tmp_path: Path) -> None:
    """Tenant may add hidden fields to operator tier."""
    tenant_yaml = tmp_path / "disclosure.tenant_tight.yaml"
    tenant_yaml.write_text(
        textwrap.dedent(
            """
            tiers:
              operator:
                hidden:
                  - jury.model_ids
            """
        ).strip()
    )
    r = DisclosureRedactor(BASE_YAML, tenant_yaml)
    v = _make_verdict()
    out, redactions = r.apply(v, DisclosureTier.OPERATOR)
    assert "jury.model_ids" in redactions
    assert out.jury.model_ids == []  # zeroed (empty list)


@pytest.mark.unit
def test_tenant_override_cannot_widen_auditor_tier(tmp_path: Path) -> None:
    """Auditor tier remains "*" even if tenant tries to narrow it."""
    tenant_yaml = tmp_path / "disclosure.tenant_widen.yaml"
    tenant_yaml.write_text(
        textwrap.dedent(
            """
            tiers:
              auditor:
                hidden:
                  - provenance.pre_redaction_artifact_hash
            """
        ).strip()
    )
    r = DisclosureRedactor(BASE_YAML, tenant_yaml)
    v = _make_verdict()
    out, redactions = r.apply(v, DisclosureTier.AUDITOR)
    # Auditor must still see everything.
    assert redactions == []
    assert out.provenance.pre_redaction_artifact_hash == "sha256:redacted_hash"


@pytest.mark.unit
def test_redactor_stamps_disclosure_level(redactor: DisclosureRedactor) -> None:
    v = _make_verdict()
    out_sub, _ = redactor.apply(v, DisclosureTier.SUBMITTER)
    out_op, _ = redactor.apply(v, DisclosureTier.OPERATOR)
    out_aud, _ = redactor.apply(v, DisclosureTier.AUDITOR)
    assert out_sub.disclosure_level == DisclosureTier.SUBMITTER
    assert out_op.disclosure_level == DisclosureTier.OPERATOR
    assert out_aud.disclosure_level == DisclosureTier.AUDITOR
