"""Tests for judge.explainer (prose rendered strictly from the claim tree)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from judge.explainer import ExplainerConfig, FabricatedFactError, RationaleInputs, render
from judge.uncertainty.bald import BALDResult
from schemas.claim import Claim, ClaimDAG, ClaimStatus, ClaimType
from schemas.jury import CaseDescriptor, ConstructionRationale, Jury
from schemas.provenance import SubmissionProvenance
from schemas.verdict import (
    Confidence,
    DominantUncertainty,
    VerdictCore,
    VerdictLabel,
)


pytestmark = pytest.mark.unit


# --- Fixtures -------------------------------------------------------------


def _prov() -> SubmissionProvenance:
    return SubmissionProvenance(
        submission_id="s-1",
        tenant_id="tnt-1",
        submission_ts=datetime(2026, 1, 1, tzinfo=timezone.utc),
        origin_hash="sha256:" + "0" * 64,
    )


def _make_claim(cid: str, text: str, *, load: bool = True, salience: float = 0.9) -> Claim:
    return Claim(
        claim_id=cid,
        text=text,
        type=ClaimType.EMPIRICAL,
        submission_provenance=_prov(),
        status=ClaimStatus.CONTESTED,
        load_bearing=load,
        salience=salience,
    )


def _make_dag(*claims: Claim) -> ClaimDAG:
    return ClaimDAG(claims=list(claims))


def _make_verdict_core() -> VerdictCore:
    return VerdictCore(
        label=VerdictLabel.CONDITIONALLY_TRUSTWORTHY,
        label_probabilities={
            VerdictLabel.LIKELY_FLAWED: 0.03,
            VerdictLabel.UNVERIFIED: 0.12,
            VerdictLabel.CONDITIONALLY_TRUSTWORTHY: 0.62,
            VerdictLabel.TRUSTWORTHY: 0.23,
        },
        point_estimate_S=0.71,
        S_lambda=0.68,
        interval_S={"lower": 0.58, "upper": 0.82, "method": "split_cp", "alpha": 0.1},
        prediction_set_label={"set": ["Conditionally_Trustworthy", "Trustworthy"]},
        agreement_invariant={"abs_diff_ord_vs_Slambda": 0.03, "passed": True},
    )


def _make_confidence(dominant: DominantUncertainty = DominantUncertainty.SEMANTIC) -> Confidence:
    return Confidence(
        score=0.71,
        aleatoric_approx=0.09,
        epistemic_approx=0.10,
        semantic_entropy_normalized=0.42,
        perturbation_stability=0.77,
        ood_flag=False,
        dominant_component=dominant,
    )


def _make_jury() -> Jury:
    case = CaseDescriptor(
        artifact_type="research_claim",
        domain_tags=["ml"],
        estimated_complexity=0.6,
        safety_criticality=0.2,
        budget_tier="standard",
    )
    return Jury(
        n_jurors=5,
        intensity="N_round_DDCR(2)",
        consensus_threshold=0.8,
        model_diversity_constraint={"family_count_min": 3},
        diversity_score=0.82,
        temperature_schedule=[0.2, 0.4, 0.6, 0.8, 1.0],
        model_ids=["m1", "m2", "m3", "m4", "m5"],
        model_family_counts={"anthropic": 2, "google": 2, "meta": 1},
        actual_consensus=0.80,
        construction_rationale=ConstructionRationale(
            case_descriptor=case,
            triggering_rule="high_complexity",
            downshifts_applied=[],
        ),
    )


def _rationale_inputs() -> RationaleInputs:
    return RationaleInputs(
        bald=BALDResult(
            aleatoric=0.09,
            epistemic=0.10,
            predictive=0.19,
            caveat="approximate under heterogeneous LLM ensembles",
            ensemble_size=5,
        ),
        semantic_entropy_norm=0.42,
        perturbation_stability=0.77,
        jury_rationale_note="",
        evidence_by_claim={"c1": ["sha256:aaaa"], "c2": []},
        dissent_by_claim={"c2": [{"dissenter": "juror_b", "rationale": "partial novelty"}]},
    )


# --- Happy path ----------------------------------------------------------


def test_render_outputs_prose_referring_to_claims_only():
    dag = _make_dag(
        _make_claim("c1", "FLOP reduction of 40%", salience=0.9),
        _make_claim("c2", "Method is novel vs Switch/ST-MoE", salience=0.7),
    )
    rationale = render(
        dag,
        _make_verdict_core(),
        _rationale_inputs(),
        _make_confidence(),
        _make_jury(),
    )
    # Both load-bearing claims appear in the rendered prose.
    assert "c1" in rationale.prose
    assert "c2" in rationale.prose
    # Jury rationale surfaces.
    assert "N_round_DDCR(2)" in rationale.prose or "jury" in rationale.prose.lower()
    assert "high_complexity" in rationale.prose
    # Dominant-uncertainty narration with glossary anchor.
    assert "semantic" in rationale.prose.lower()
    assert "GLOSSARY" in rationale.prose.upper()
    # load_bearing_claims are those we passed in.
    ids = {c.claim_id for c in rationale.load_bearing_claims}
    assert ids == {"c1", "c2"}


def test_dominant_uncertainty_selection_renders_correctly():
    dag = _make_dag(_make_claim("c1", "x"))
    for comp in (
        DominantUncertainty.ALEATORIC,
        DominantUncertainty.EPISTEMIC,
        DominantUncertainty.SEMANTIC,
        DominantUncertainty.PERTURBATION,
    ):
        conf = _make_confidence(dominant=comp)
        r = render(
            dag, _make_verdict_core(), _rationale_inputs(), conf, _make_jury()
        )
        assert comp.value in r.prose.lower()


def test_evidence_hashes_surface_in_prose_and_records():
    dag = _make_dag(
        _make_claim("c1", "evidence-backed claim", salience=0.9),
    )
    ri = _rationale_inputs()
    r = render(dag, _make_verdict_core(), ri, _make_confidence(), _make_jury())
    # Evidence hash should appear in prose and in the structured records.
    assert "sha256:aaaa" in r.prose
    lb = [c for c in r.load_bearing_claims if c.claim_id == "c1"][0]
    assert lb.evidence_hashes == ["sha256:aaaa"]


def test_dissent_flows_into_rationale():
    dag = _make_dag(
        _make_claim("c1", "main claim", salience=0.9),
        _make_claim("c2", "contested", salience=0.7),
    )
    ri = _rationale_inputs()
    r = render(dag, _make_verdict_core(), ri, _make_confidence(), _make_jury())
    assert any("partial novelty" in d.get("rationale", "") for d in r.dissent_log)


# --- Property: no fabricated facts (§3.6 invariant) ---------------------


def test_fabricated_claim_detected_when_load_bearing_id_absent_from_dag():
    """If a load-bearing entry references an id NOT in the DAG, raise.

    This is the fabrication guard: a narrator cannot introduce claim_ids
    that are not present in the graph.
    """
    dag = _make_dag(_make_claim("c1", "real claim"))
    # Inject a claim that references a phantom id by constructing a DAG
    # where the load-bearing selection would somehow yield a non-present
    # id. We achieve this by passing a DAG whose claims do not include
    # what the selector returns.
    from judge import explainer

    def _bad_selector(_dag, _cap):
        ghost = _make_claim("ghost", "fabricated", salience=0.99)
        return [ghost]

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            explainer, "_select_load_bearing", _bad_selector
        )
        with pytest.raises(FabricatedFactError):
            render(
                dag,
                _make_verdict_core(),
                _rationale_inputs(),
                _make_confidence(),
                _make_jury(),
            )
    finally:
        monkeypatch.undo()


def test_non_present_fact_in_template_arg_rejected():
    """Introduce a claim id in evidence_by_claim that does NOT map to any
    claim in the DAG; the explainer only renders facts for load-bearing
    claims from the DAG, so the phantom evidence must not leak.
    """
    dag = _make_dag(_make_claim("c1", "real claim"))
    ri = _rationale_inputs()
    ri.evidence_by_claim["phantom-id"] = ["sha256:phantom"]
    r = render(dag, _make_verdict_core(), ri, _make_confidence(), _make_jury())
    # Phantom hash must not appear in the rendered prose.
    assert "sha256:phantom" not in r.prose
    # Nor in the load_bearing_claims records.
    assert all(c.claim_id != "phantom-id" for c in r.load_bearing_claims)


def test_claim_graph_ref_is_deterministic_hash():
    dag = _make_dag(
        _make_claim("c1", "a"),
        _make_claim("c2", "b"),
    )
    r1 = render(dag, _make_verdict_core(), _rationale_inputs(), _make_confidence(), _make_jury())
    r2 = render(dag, _make_verdict_core(), _rationale_inputs(), _make_confidence(), _make_jury())
    assert r1.claim_graph_ref == r2.claim_graph_ref
    assert len(r1.claim_graph_ref) == 64


def test_prose_empty_when_no_load_bearing_claims():
    dag = _make_dag(_make_claim("c1", "non-load", load=False, salience=None))
    r = render(dag, _make_verdict_core(), _rationale_inputs(), _make_confidence(), _make_jury())
    # Header present but no claims listed.
    assert "no load-bearing claims" in r.prose.lower()


def test_explainer_config_customizes_glossary_and_cap():
    dag = _make_dag(*[_make_claim(f"c{i}", f"c{i} text", salience=1.0 - i * 0.05) for i in range(20)])
    cfg = ExplainerConfig(glossary_url="docs/CUSTOM.md", max_claims_in_prose=5)
    r = render(
        dag,
        _make_verdict_core(),
        _rationale_inputs(),
        _make_confidence(),
        _make_jury(),
        config=cfg,
    )
    assert "docs/CUSTOM.md" in r.prose
    assert len(r.load_bearing_claims) == 5
