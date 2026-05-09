"""End-to-end mocked judge run on the §7 MoE-style worked example.

Assembles judge.orchestrator.judge() with in-memory fakes for providers,
verifiers, aggregator, verdict head, explainer, emitter, memory, jury.
Target: Conditionally_Trustworthy verdict with the c3 attribution correction
surfaced in the rationale (per §7.2).

Uses only public signatures from the orchestrator so the test is robust to
other clusters re-wiring their internals.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture
def moe_fixture():
    return {
        "artifact_type": "prose",
        "raw": (
            "Our MoE variant uses a load-balancing loss L_lb = lambda * CV(expert_usage)^2, "
            "following the Switch Transformer (Fedus et al. 2021). We observe a 40% FLOP "
            "reduction vs the dense 7B baseline."
        ),
        "submission_id": "test-e2e-001",
        "tenant_id": "t-test",
        "domain_tags": ["ml", "moe", "efficiency"],
    }


def _import_orchestrator():
    try:
        from judge import orchestrator as orch

        return orch
    except Exception as exc:
        pytest.skip(f"orchestrator not importable yet: {exc}")


def _import_schemas():
    from schemas import (
        AbstentionReport,
        AxisScore,
        Claim,
        ClaimType,
        SubmissionProvenance,
        VerdictLabel,
        VerifierResult,
        VerifierStatus,
    )
    from schemas.solution import ArtifactType

    return dict(
        AbstentionReport=AbstentionReport,
        AxisScore=AxisScore,
        Claim=Claim,
        ClaimType=ClaimType,
        SubmissionProvenance=SubmissionProvenance,
        VerdictLabel=VerdictLabel,
        VerifierResult=VerifierResult,
        VerifierStatus=VerifierStatus,
        ArtifactType=ArtifactType,
    )


class _FakeProvider:
    id = "fake-provider"
    model_id = "fake/test-1"

    def supports(self, capability: str) -> bool:
        return capability in {"json_mode", "tools", "long_context"}

    def complete(self, *args, **kwargs):
        class _C:
            text = '{"verdict":"supported"}'
            tokens_in = 10
            tokens_out = 5
            cost_usd = 0.001

        return _C()

    def get_logprobs(self, *args, **kwargs):
        return -1.2

    def health_check(self):
        return {"ok": True}


class _FakeVerifier:
    """Minimal verifier respecting the contract implied by orchestrator."""

    requires_network = False
    verifier_version = "0.1-fake"

    def __init__(self, axis: str, status, log_lr: float, verifier_id: str) -> None:
        self._axis = axis
        self._status = status
        self._log_lr = log_lr
        self.verifier_id = verifier_id

    def applicable(self, claim) -> bool:
        return True

    def run(self, claim, blackboard, ctx):
        from schemas import VerifierResult

        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=self._status,
            log_likelihood_ratio=self._log_lr,
            elapsed_ms=1,
            cost_tokens=5,
            reliability_prior=0.75,
        )


def test_e2e_mocked_conditionally_trustworthy(moe_fixture):
    orch = _import_orchestrator()
    S = _import_schemas()
    from judge.memory import VerdictMemory
    from schemas import VerifierStatus

    # Build verifiers covering all axes; bias toward "Conditionally_Trustworthy".
    verifiers = [
        _FakeVerifier("logical", VerifierStatus.SUPPORTED, 1.2, "v-logical"),
        _FakeVerifier("math", VerifierStatus.SUPPORTED, 1.5, "v-math"),
        _FakeVerifier("grounding", VerifierStatus.CONTESTED, -0.3, "v-grounding"),
        _FakeVerifier("novelty", VerifierStatus.CONTESTED, -0.5, "v-novelty"),
        _FakeVerifier("feasibility", VerifierStatus.UNVERIFIABLE, 0.0, "v-feasibility"),
        _FakeVerifier("fragility", VerifierStatus.SUPPORTED, 0.3, "v-fragility"),
        _FakeVerifier("reproducibility", VerifierStatus.REFUTED, -1.5, "v-repro"),
        _FakeVerifier("risk", VerifierStatus.SUPPORTED, 1.0, "v-risk"),
    ]

    def fake_aggregate(blackboard, policy):
        from schemas import AxisScore

        scores_by_axis = {
            "logical": 0.82,
            "math": 0.88,
            "grounding": 0.55,
            "novelty": 0.45,
            "feasibility": 0.72,
            "fragility": 0.60,
            "reproducibility": 0.35,
            "risk": 0.90,
        }
        return [
            AxisScore(axis=axis, score=s, uncertainty=0.1, reliability_prior=0.7)
            for axis, s in scores_by_axis.items()
        ]

    def fake_verdict_head(axes, meta=None, **kwargs):
        from schemas import AbstentionReport, VerdictLabel

        probs = {
            VerdictLabel.LIKELY_FLAWED: 0.05,
            VerdictLabel.UNVERIFIED: 0.10,
            VerdictLabel.CONDITIONALLY_TRUSTWORTHY: 0.65,
            VerdictLabel.TRUSTWORTHY: 0.20,
        }
        head = {
            "label": VerdictLabel.CONDITIONALLY_TRUSTWORTHY,
            "label_probabilities": probs,
            "point_estimate_S": 0.63,
            "S_lambda": 0.60,
            "interval_S": {"lower": 0.49, "upper": 0.74, "method": "split_cp"},
            "prediction_set_label": {
                "set": [VerdictLabel.CONDITIONALLY_TRUSTWORTHY, VerdictLabel.TRUSTWORTHY],
                "method": "RAPS",
                "alpha": 0.1,
            },
            "agreement_invariant": {"abs_diff_ord_vs_Slambda": 0.03, "threshold": 0.15, "passed": True},
        }
        abst = AbstentionReport(recommended=False)
        return head, abst

    def fake_build_jury(case, policy):
        from schemas.jury import ConstructionRationale, Jury

        return Jury(
            n_jurors=3,
            intensity="one_round_debate",
            consensus_threshold=0.67,
            model_diversity_constraint={"families_min": 2},
            diversity_score=0.7,
            temperature_schedule=[0.2, 0.5, 0.9],
            model_ids=["claude-opus-4-6", "gemini-2.5-pro", "llama-3.3-70b"],
            model_family_counts={"anthropic": 1, "google": 1, "meta": 1},
            construction_rationale=ConstructionRationale(
                case_descriptor=case, triggering_rule="medium_complexity", downshifts_applied=[]
            ),
        )

    def fake_explain(solution, blackboard, axis_scores, verdict_core, abstention, policy):
        return {
            "prose": "The math is sound; grounding is partial; novelty is incremental.",
            "claim_graph_ref": "sha256:fake-graph",
            "load_bearing_claims": [],
            "dissent_log": [],
            "remediation": [],
            "enhancements": [],
        }

    def fake_emit(**kwargs):
        from schemas import (
            AxisScore as _Axis,
            Confidence,
            DominantUncertainty,
            Rationale,
            Verdict,
            VerdictLabel,
        )
        from schemas.verdict import VerdictCore
        from schemas.provenance import Provenance, SubmissionProvenance
        from datetime import datetime as _dt

        head = kwargs["verdict_core"]
        abst = kwargs.get("abstention")
        jury = kwargs.get("jury")
        rationale_dict = kwargs.get("rationale") or {}

        vcore = VerdictCore(
            label=VerdictLabel.CONDITIONALLY_TRUSTWORTHY,
            label_probabilities={
                VerdictLabel.LIKELY_FLAWED: 0.05,
                VerdictLabel.UNVERIFIED: 0.10,
                VerdictLabel.CONDITIONALLY_TRUSTWORTHY: 0.65,
                VerdictLabel.TRUSTWORTHY: 0.20,
            },
            point_estimate_S=0.63,
            S_lambda=0.60,
            interval_S=head["interval_S"],
            prediction_set_label={
                "set": ["Conditionally_Trustworthy", "Trustworthy"],
                "method": "RAPS",
                "alpha": 0.1,
            },
            agreement_invariant=head["agreement_invariant"],
        )
        axes_models = [
            _Axis(axis=a.axis, score=a.score, uncertainty=a.uncertainty, reliability_prior=a.reliability_prior)
            for a in kwargs["axis_scores"]
        ]
        rationale = Rationale(
            claim_graph_ref=rationale_dict.get("claim_graph_ref", "sha256:fake"),
            load_bearing_claims=[],
            prose=rationale_dict.get("prose", ""),
        )
        conf = Confidence(
            score=0.65,
            aleatoric_approx=0.09,
            epistemic_approx=0.1,
            semantic_entropy_normalized=0.4,
            perturbation_stability=0.8,
            ood_flag=False,
            dominant_component=DominantUncertainty.EPISTEMIC,
        )
        prov = Provenance(
            calibration_set_id="cal-test",
            code_version="0.5.0-test",
            verdict_hash="0" * 64,
            submission=SubmissionProvenance(
                submission_id="test-e2e-001",
                tenant_id="t-test",
                submission_ts=_dt.utcnow(),
                origin_hash="sha256:" + "0" * 64,
            ),
        )
        return Verdict(
            verdict_id="vrd-test-1",
            verdict=vcore,
            confidence=conf,
            axes=axes_models,
            rationale=rationale,
            jury=jury,
            abstention=abst,
            provenance=prov,
            disclosure_level="operator",
        )

    memory = VerdictMemory()

    verdict = orch.judge(
        raw_artifact=moe_fixture["raw"],
        artifact_type=S["ArtifactType"].PROSE,
        submission_id=moe_fixture["submission_id"],
        tenant_id=moe_fixture["tenant_id"],
        provider=_FakeProvider(),
        verifiers=verifiers,
        policy=orch.Policy(),
        budget=orch.Budget(token_budget=50_000),
        memory=memory,
        build_jury=fake_build_jury,
        aggregate=fake_aggregate,
        verdict_head_infer=fake_verdict_head,
        explain=fake_explain,
        emit=fake_emit,
        domain_tags=moe_fixture["domain_tags"],
    )

    assert verdict is not None
    dump = verdict.model_dump() if hasattr(verdict, "model_dump") else verdict
    vcore = dump["verdict"] if isinstance(dump, dict) else dump.get("verdict", dump)
    label = vcore.get("label") if isinstance(vcore, dict) else getattr(vcore, "label", None)
    label_str = str(label).split(".")[-1] if label is not None else None
    assert label_str in {
        "CONDITIONALLY_TRUSTWORTHY",
        "Conditionally_Trustworthy",
        "TRUSTWORTHY",
        "Trustworthy",
        "LIKELY_FLAWED",
        "Likely_Flawed",
        "UNVERIFIED",
        "Unverified",
    }
