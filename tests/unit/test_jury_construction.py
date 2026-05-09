"""Unit tests for `judge/jury.py::build_jury` — all DYNAMIC JURY CONSTRUCTION rules."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from judge.jury import HomogeneousJuryError, build_jury
from schemas.jury import CaseDescriptor


pytestmark = pytest.mark.unit


# A synthetic, well-diversified registry used by all tests (avoids coupling
# to the real providers.yaml for identity/ordering stability).
_DIVERSE_REGISTRY = [
    {"id": "a1", "family": "anthropic"},
    {"id": "g1", "family": "google"},
    {"id": "m1", "family": "meta"},
    {"id": "s1", "family": "mistral"},
    {"id": "z1", "family": "amazon"},
    {"id": "a2", "family": "anthropic"},
    {"id": "g2", "family": "google"},
    {"id": "m2", "family": "meta"},
    {"id": "s2", "family": "mistral"},
]

# A deliberately homogeneous registry (for the homogeneity test).
_HOMOGENEOUS = [
    {"id": f"a{i}", "family": "anthropic"} for i in range(7)
]


def _policy(max_jurors: int = 11) -> SimpleNamespace:
    return SimpleNamespace(max_jurors=max_jurors)


def _case(
    *,
    artifact_type: str = "research_claim",
    complexity: float = 0.1,
    safety: float = 0.0,
    adversarial: bool = False,
    budget: str = "deep",
) -> CaseDescriptor:
    return CaseDescriptor(
        artifact_type=artifact_type,
        estimated_complexity=complexity,
        safety_criticality=safety,
        adversarial_flag=adversarial,
        budget_tier=budget,
    )


def test_low_complexity_low_safety_single_pass():
    case = _case(complexity=0.1, safety=0.1, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=0)
    assert jury.n_jurors == 1
    assert jury.intensity == "single_pass"
    assert jury.consensus_threshold == 0.5
    assert jury.construction_rationale.triggering_rule == "low_complexity_low_safety"


def test_medium_complexity_triggers_3_jurors_one_round():
    case = _case(complexity=0.5, safety=0.1, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=1)
    assert jury.n_jurors == 3
    assert jury.intensity == "one_round_debate"
    assert jury.consensus_threshold == pytest.approx(0.67)


def test_high_complexity_triggers_5_jurors_ddcr2():
    case = _case(complexity=0.9, safety=0.2, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=2)
    assert jury.n_jurors == 5
    assert jury.intensity == "N_round_DDCR(2)"
    assert jury.consensus_threshold == 0.8


def test_high_safety_triggers_5_jurors():
    case = _case(complexity=0.2, safety=0.7, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=3)
    assert jury.n_jurors == 5
    assert jury.intensity == "N_round_DDCR(2)"


def test_safety_critical_triggers_7_jurors_ddcr3():
    case = _case(complexity=0.5, safety=0.95, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=4)
    assert jury.n_jurors == 7
    assert jury.intensity == "N_round_DDCR(3)"
    assert jury.consensus_threshold == pytest.approx(0.85)


def test_adversarial_flag_triggers_safety_critical_rule():
    case = _case(complexity=0.1, safety=0.0, adversarial=True, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=4)
    assert jury.n_jurors == 7
    assert jury.construction_rationale.triggering_rule == "safety_critical_or_adversarial"


def test_math_proof_profile_n3_one_round_debate():
    case = _case(artifact_type="math_proof", complexity=0.9, safety=0.0, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=5)
    assert jury.n_jurors == 3
    assert jury.intensity == "one_round_debate"
    assert jury.construction_rationale.triggering_rule == "math_proof"


def test_budget_downshift_quick_screen_caps_n_and_intensity():
    case = _case(complexity=0.9, safety=0.0, budget="quick-screen")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=6)
    assert jury.n_jurors == 1
    assert jury.intensity == "single_pass"
    downshifts = jury.construction_rationale.downshifts_applied
    assert any("juror_cap" in d for d in downshifts)


def test_budget_downshift_standard_caps_to_3_and_one_round():
    case = _case(complexity=0.99, safety=0.0, budget="standard")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=7)
    assert jury.n_jurors == 3
    assert jury.intensity == "one_round_debate"


def test_policy_max_jurors_enforced_even_in_deep_budget():
    case = _case(complexity=0.5, safety=0.0, adversarial=True, budget="deep")
    # Try to force more than allowed: the case rule wants 7 but policy caps at 3.
    jury = build_jury(case, _policy(max_jurors=3), registry=_DIVERSE_REGISTRY, seed=8)
    assert jury.n_jurors == 3


def test_homogeneous_jury_rejected():
    case = _case(complexity=0.9, safety=0.2, budget="deep")
    with pytest.raises(HomogeneousJuryError):
        build_jury(case, _policy(), registry=_HOMOGENEOUS, seed=9)


def test_pure_function_determinism_same_seed_same_result():
    case = _case(complexity=0.5, safety=0.1, budget="deep")
    a = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=42)
    b = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=42)
    assert a.model_ids == b.model_ids
    assert a.temperature_schedule == b.temperature_schedule
    assert a.model_family_counts == b.model_family_counts


def test_construction_rationale_persisted():
    case = _case(complexity=0.5, safety=0.1, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=10)
    r = jury.construction_rationale
    assert r.case_descriptor == case
    assert r.triggering_rule == "medium_complexity"


def test_family_counts_reported():
    case = _case(complexity=0.9, safety=0.2, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=11)
    counts = jury.model_family_counts
    # 5 jurors picked round-robin across ≥ 5 families.
    assert sum(counts.values()) == 5
    # No family exceeds 50% (else HomogeneousJuryError would raise).
    for fam, c in counts.items():
        assert c <= 2, f"{fam}={c}"


def test_diversity_score_in_range():
    case = _case(complexity=0.9, safety=0.2, budget="deep")
    jury = build_jury(case, _policy(), registry=_DIVERSE_REGISTRY, seed=12)
    assert 0.0 <= jury.diversity_score <= 1.0
