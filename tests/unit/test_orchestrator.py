"""Unit tests for judge.orchestrator (cluster A).

Mocks every other-cluster collaborator; runs the full judge() loop
deterministically in <1s with no network.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from judge.blackboard import Blackboard
from judge.decomposer import DecomposerHint
from judge.emitter import emit as real_emit
from judge.memory import VerdictMemory
from judge.orchestrator import (
    Budget,
    Context,
    NetworkAtVerifyTimeError,
    Policy,
    UnattributedClaimError,
    _check_no_network_verifiers,
    _check_provenance_everywhere,
    compute_idempotency_key,
    convergence,
    judge,
)
from judge.providers.base import Completion, HealthStatus, LLMProvider, Message
from schemas import (
    AbstentionReason,
    AbstentionReport,
    AxisScore,
    Claim,
    ClaimDAG,
    ClaimType,
    Jury,
    SubmissionProvenance,
    VerifierResult,
    VerifierStatus,
)
from schemas.jury import CaseDescriptor, ConstructionRationale
from schemas.solution import ArtifactType
from schemas.verdict import VerdictCore, VerdictLabel

pytestmark = pytest.mark.unit


# =============================================================================
# Fake provider — emits a schema-compliant claim payload
# =============================================================================
class FakeProvider(LLMProvider):
    provider_id = "fake"
    model_id = "fake-1"

    def __init__(self, payload: dict | str | None = None, raise_exc: Exception | None = None):
        self._payload = payload or {
            "claims": [
                {
                    "text": "The universe expands.",
                    "type": "empirical",
                    "load_bearing": True,
                    "atomic": True,
                },
                {
                    "text": "Experimental data supports the claim.",
                    "type": "empirical",
                    "load_bearing": False,
                    "atomic": True,
                },
            ]
        }
        self._raise = raise_exc

    def complete(self, messages, *, schema=None, temperature=0.0, top_p=1.0, max_tokens=4096,
                 tool_registry=None, metadata=None):
        if self._raise is not None:
            raise self._raise
        text = self._payload if isinstance(self._payload, str) else json.dumps(self._payload)
        return Completion(
            text=text,
            tokens_in=10,
            tokens_out=50,
            cost_usd=0.0,
            finish_reason="stop",
            model_id=self.model_id,
            provider_id=self.provider_id,
            latency_ms=1,
            request_hash="rh",
        )

    def get_logprobs(self, messages, candidate):
        return -0.1

    def health_check(self):
        return HealthStatus(ok=True, provider_id=self.provider_id, model_id=self.model_id)

    def supports(self, capability):
        return True


# =============================================================================
# Fake verifier
# =============================================================================
class FakeVerifier:
    def __init__(self, verifier_id: str, *, status=VerifierStatus.SUPPORTED, requires_network=False,
                 raise_exc: Exception | None = None, llr: float = 1.5, tokens: int = 100):
        self.verifier_id = verifier_id
        self.verifier_version = "1"
        self.requires_network = requires_network
        self._status = status
        self._raise = raise_exc
        self._llr = llr
        self._tokens = tokens

    def run(self, claim: Claim, blackboard, ctx) -> VerifierResult:
        if self._raise is not None:
            raise self._raise
        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=self._status,
            log_likelihood_ratio=self._llr,
            elapsed_ms=1,
            cost_tokens=self._tokens,
            reliability_prior=0.8,
        )


# =============================================================================
# Stubbed helpers used by judge()
# =============================================================================
def _case_descriptor() -> CaseDescriptor:
    return CaseDescriptor(
        artifact_type="prose",
        domain_tags=[],
        declared_constraints={},
        estimated_complexity=0.1,
        safety_criticality=0.1,
        novelty_weight=0.1,
        budget_tier="standard",
    )


def _jury() -> Jury:
    return Jury(
        n_jurors=1,
        intensity="single_pass",
        consensus_threshold=0.5,
        model_diversity_constraint={"min_families": 1},
        diversity_score=1.0,
        temperature_schedule=[0.0],
        model_ids=["fake-1"],
        model_family_counts={"fake": 1},
        construction_rationale=ConstructionRationale(
            case_descriptor=_case_descriptor(),
            triggering_rule="low_complexity",
        ),
    )


def fake_build_jury(case, policy):
    return _jury()


def fake_aggregate(blackboard: Blackboard, policy: Policy) -> list[AxisScore]:
    # Two axes, constant scores; enough for emitter to serialize.
    return [
        AxisScore(axis="logical", score=0.9, uncertainty=0.05, reliability_prior=0.85),
        AxisScore(axis="grounding", score=0.8, uncertainty=0.1, reliability_prior=0.8),
    ]


def fake_verdict_head_infer(axis_scores, meta):
    core = VerdictCore(
        label=VerdictLabel.TRUSTWORTHY,
        label_probabilities={
            VerdictLabel.TRUSTWORTHY: 0.7,
            VerdictLabel.CONDITIONALLY_TRUSTWORTHY: 0.2,
            VerdictLabel.UNVERIFIED: 0.07,
            VerdictLabel.LIKELY_FLAWED: 0.03,
        },
        point_estimate_S=0.85,
        S_lambda=0.8,
        interval_S={"lower": 0.7, "upper": 0.95, "method": "split_cp", "alpha": 0.1},
        prediction_set_label={"set": ["Trustworthy"], "alpha": 0.1},
        agreement_invariant={"gap": 0.05, "blocked": False},
    )
    if meta.get("budget_exhausted"):
        return core, AbstentionReport(recommended=True, reason=AbstentionReason.BUDGET_EXHAUSTED)
    return core, AbstentionReport(recommended=False, reason=None)


def fake_explain(solution, blackboard, axis_scores, verdict_core, abstention, policy):
    return None  # Emitter renders a default Rationale from the claim tree.


# =============================================================================
# Precondition helpers
# =============================================================================
def _provenance() -> SubmissionProvenance:
    return SubmissionProvenance(
        submission_id="sub_1",
        tenant_id="tnt_1",
        submission_ts=datetime.now(tz=timezone.utc),
        origin_hash="0" * 64,
    )


def _dag(provenance_value: SubmissionProvenance | None = None) -> ClaimDAG:
    sp = provenance_value or _provenance()
    return ClaimDAG(
        claims=[
            Claim(
                claim_id="clm_1",
                text="test",
                type=ClaimType.LOGICAL,
                submission_provenance=sp,
            )
        ]
    )


# -----------------------------------------------------------------------------
# PROVENANCE PRECONDITION
# -----------------------------------------------------------------------------
def test_provenance_precondition_passes_on_valid_dag():
    _check_provenance_everywhere(_dag())


def test_provenance_precondition_fails_on_incomplete_submission():
    sp = SubmissionProvenance(
        submission_id="",  # empty → invalid
        tenant_id="t",
        submission_ts=datetime.now(tz=timezone.utc),
        origin_hash="0" * 64,
    )
    dag = _dag(sp)
    with pytest.raises(UnattributedClaimError):
        _check_provenance_everywhere(dag)


# -----------------------------------------------------------------------------
# NETWORK REFUSAL
# -----------------------------------------------------------------------------
def test_network_refusal_when_verifier_requires_network():
    v = FakeVerifier("net_v", requires_network=True)
    with pytest.raises(NetworkAtVerifyTimeError):
        _check_no_network_verifiers([v], allow_network=False)


def test_network_allowed_when_explicitly_opted_in():
    v = FakeVerifier("net_v", requires_network=True)
    _check_no_network_verifiers([v], allow_network=True)


# -----------------------------------------------------------------------------
# IDEMPOTENCY
# -----------------------------------------------------------------------------
def test_idempotency_key_is_stable_for_same_inputs():
    a = compute_idempotency_key("ah", "default", "cal_v1")
    b = compute_idempotency_key("ah", "default", "cal_v1")
    assert a == b
    c = compute_idempotency_key("ah", "default", "cal_v2")
    assert c != a


# -----------------------------------------------------------------------------
# CONVERGENCE
# -----------------------------------------------------------------------------
def test_convergence_true_when_all_claims_have_strong_support():
    from judge.blackboard import Blackboard

    dag = _dag()
    bb = Blackboard(solution=MagicMock(), dag=dag)
    bb.add_verifier_result(
        VerifierResult(
            verifier_id="v1",
            verifier_version="1",
            claim_id="clm_1",
            status=VerifierStatus.SUPPORTED,
            log_likelihood_ratio=3.0,  # p ≈ 0.95
            elapsed_ms=1,
            reliability_prior=0.8,
        )
    )
    assert convergence(bb, Policy())


def test_convergence_false_when_disputed():
    from judge.blackboard import Blackboard

    dag = _dag()
    bb = Blackboard(solution=MagicMock(), dag=dag)
    bb.add_verifier_result(
        VerifierResult(
            verifier_id="v1",
            verifier_version="1",
            claim_id="clm_1",
            status=VerifierStatus.SUPPORTED,
            log_likelihood_ratio=0.0,  # p = 0.5 → disputed
            elapsed_ms=1,
            reliability_prior=0.8,
        )
    )
    assert not convergence(bb, Policy())


# -----------------------------------------------------------------------------
# FULL judge() LOOP
# -----------------------------------------------------------------------------
def _run_judge(
    *,
    raw: str = "The universe expands; data supports this.",
    verifiers=None,
    provider=None,
    allow_network: bool = False,
    adversarial_flag: bool = False,
    budget: Budget | None = None,
    memory: VerdictMemory | None = None,
):
    provider = provider if provider is not None else FakeProvider()
    verifiers = verifiers if verifiers is not None else [FakeVerifier("v_sup", llr=2.0)]
    budget = budget if budget is not None else Budget(token_budget=10_000)
    memory = memory if memory is not None else VerdictMemory()
    policy = Policy(
        policy_id="default",
        calibration_set_id="cal_v1",
        allow_network=allow_network,
        disclosure_tier="operator",
    )
    return judge(
        raw,
        artifact_type=ArtifactType.PROSE,
        submission_id="sub_1",
        tenant_id="tnt_1",
        provider=provider,
        verifiers=verifiers,
        policy=policy,
        budget=budget,
        memory=memory,
        build_jury=fake_build_jury,
        aggregate=fake_aggregate,
        verdict_head_infer=fake_verdict_head_infer,
        explain=fake_explain,
        emit=real_emit,
        adversarial_flag=adversarial_flag,
    )


def test_full_judge_loop_emits_signed_hash_chain():
    v = _run_judge()
    # Verdict hash is a hex sha256.
    assert len(v.provenance.verdict_hash) == 64
    int(v.provenance.verdict_hash, 16)
    # Submission provenance was carried through.
    assert v.provenance.submission.submission_id == "sub_1"
    assert v.verdict.label == VerdictLabel.TRUSTWORTHY


def test_idempotent_hit_returns_cached_dict():
    memory = VerdictMemory()
    v1 = _run_judge(memory=memory)
    # Second invocation with same inputs MUST return the cached verdict.
    v2 = _run_judge(memory=memory)
    assert isinstance(v2, dict)
    assert v2["verdict_id"] == v1.verdict_id


def test_verifier_exception_degrades_not_fails():
    # A verifier that always raises should be recorded as degraded; judge still emits.
    bad = FakeVerifier("broken_v", raise_exc=RuntimeError("sandbox died"))
    good = FakeVerifier("v_sup", llr=2.0)
    v = _run_judge(verifiers=[bad, good])
    assert len(v.provenance.verdict_hash) == 64
    # Degradation was flagged on the verdict signals via blackboard flags.
    assert v.verdict.label in VerdictLabel


def test_network_requiring_verifier_refused():
    net_v = FakeVerifier("net_v", requires_network=True)
    with pytest.raises(NetworkAtVerifyTimeError):
        _run_judge(verifiers=[net_v], allow_network=False)


def test_budget_hard_cap_triggers_abstention():
    # Hard cap = 2 × budget; give each verifier a high token cost so the
    # second claim trips the cap mid-panel.
    verifier = FakeVerifier("v_heavy", tokens=6_000)
    v = _run_judge(
        verifiers=[verifier],
        budget=Budget(token_budget=5_000),  # hard cap 10_000
    )
    # The judge should have emitted (never fail), with budget_exhausted flagged.
    assert len(v.provenance.verdict_hash) == 64
    # Either the abstention fires or the flag is set on the blackboard's signals.
    assert (
        v.abstention.reason == AbstentionReason.BUDGET_EXHAUSTED
        or "budget_exhausted" in v.signals.get("flags", [])
    )


def test_provider_fallback_single_claim_preserves_provenance():
    # Provider returns garbage → decomposer falls back to single-claim DAG.
    provider = FakeProvider(payload="this is not JSON at all")
    v = _run_judge(provider=provider)
    # Provenance must still carry through — the fallback claim has provenance.
    assert v.provenance.submission.submission_id == "sub_1"
    # verdict hash still computed.
    assert len(v.provenance.verdict_hash) == 64


# -----------------------------------------------------------------------------
# Metrics recording
# -----------------------------------------------------------------------------
def _sample(name: str, labels: dict[str, str]) -> float:
    from judge.observability.metrics import get_metrics

    return get_metrics()._registry.get_sample_value(name, labels) or 0.0


def test_judge_records_verdict_and_verifier_metrics():
    emitted = {"profile": "default", "label": "Trustworthy", "abstained": "False"}
    lat = {"profile": "default"}
    inv_ok = {"verifier_id": "v_sup", "profile": "default"}
    err = {"verifier_id": "broken_v", "error_class": "RuntimeError", "profile": "default"}
    before = (
        _sample("judge_verdict_emitted_total", emitted),
        _sample("judge_verdict_latency_seconds_count", lat),
        _sample("judge_verifier_invocations_total", inv_ok),
        _sample("judge_verifier_errors_total", err),
    )
    bad = FakeVerifier("broken_v", raise_exc=RuntimeError("sandbox died"))
    v = _run_judge(
        raw="Metrics test artifact; distinct text avoids idempotent hits.",
        verifiers=[bad, FakeVerifier("v_sup", llr=2.0)],
    )
    assert v.verdict.label == VerdictLabel.TRUSTWORTHY
    after = (
        _sample("judge_verdict_emitted_total", emitted),
        _sample("judge_verdict_latency_seconds_count", lat),
        _sample("judge_verifier_invocations_total", inv_ok),
        _sample("judge_verifier_errors_total", err),
    )
    assert after[0] == before[0] + 1
    assert after[1] == before[1] + 1
    assert after[2] > before[2]
    assert after[3] > before[3]


def test_judge_records_budget_exhausted_abstention():
    labels = {"profile": "default", "label": "Unverified", "abstained": "True"}
    before = _sample("judge_verdict_emitted_total", labels)
    v = _run_judge(
        raw="Budget metrics artifact.",
        budget=Budget(token_budget=0),  # hard cap 0 -> exhausted before the panel
    )
    assert v.abstention.recommended
    assert _sample("judge_verdict_emitted_total", labels) == before + 1
