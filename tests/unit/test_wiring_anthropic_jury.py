from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from judge import wiring_anthropic as wa
from judge.orchestrator import Policy


@pytest.fixture
def repo_calibration_root() -> Path:
    return Path(__file__).resolve().parents[2] / "calibration"


def _diverse_registry() -> list[dict[str, Any]]:
    """Synthetic registry spanning 4 families. build_jury needs entries with
    `id`, `family`, and `capability_rank`."""
    return [
        {"id": "a1", "family": "anthropic", "provider": "bedrock_runtime", "model_id": "m1", "capability_rank": 1},
        {"id": "q1", "family": "qwen", "provider": "bedrock_mantle", "model_id": "m2", "capability_rank": 1},
        {"id": "m1", "family": "mistral", "provider": "bedrock_mantle", "model_id": "m3", "capability_rank": 1},
        {"id": "z1", "family": "zhipu", "provider": "bedrock_mantle", "model_id": "m4", "capability_rank": 1},
        {"id": "d1", "family": "deepseek", "provider": "bedrock_mantle", "model_id": "m5", "capability_rank": 1},
    ]


class _FakeProvider:
    def __init__(self, pid: str, model: str) -> None:
        self.provider_id = pid
        self.model_id = model

    def complete(self, *args, **kwargs):  # noqa: ARG002
        raise NotImplementedError

    def health_check(self):
        return None

    def supports(self, capability):  # noqa: ARG002
        return False


def _fake_pool() -> dict[str, Any]:
    return {
        "a1": _FakeProvider("a1", "m1"),
        "q1": _FakeProvider("q1", "m2"),
        "m1": _FakeProvider("m1", "m3"),
        "z1": _FakeProvider("z1", "m4"),
        "d1": _FakeProvider("d1", "m5"),
    }


from schemas.jury import CaseDescriptor


def _FakeCase() -> CaseDescriptor:
    return CaseDescriptor(
        artifact_type="prose",
        safety_criticality=0.9,  # pushes rule into multi-juror territory
        estimated_complexity=0.9,
        adversarial_flag=False,
        budget_tier="deep",
    )


def _policy(max_jurors: int = 11) -> Policy:
    return Policy(max_jurors=max_jurors, budget_tier="deep")


def test_desired_jury_size_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JUDGE_JURY_SIZE", raising=False)
    assert wa._desired_jury_size() == 5


def test_desired_jury_size_clamped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_JURY_SIZE", "99")
    assert wa._desired_jury_size() == 11
    monkeypatch.setenv("JUDGE_JURY_SIZE", "-4")
    assert wa._desired_jury_size() == 1
    monkeypatch.setenv("JUDGE_JURY_SIZE", "nonsense")
    assert wa._desired_jury_size() == 5


def test_build_real_jury_size_5(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_JURY_SIZE", "5")
    monkeypatch.delenv("JUDGE_JURY_INTENSITY_FLOOR", raising=False)
    pool = _fake_pool()
    registry = _diverse_registry()
    jury_ref: list[Any] = [None]
    build = wa._build_real_jury(pool, registry, jury_ref)
    jury = build(_FakeCase(), _policy())
    assert jury.n_jurors in (3, 5, 7)  # downshift parity/cap may shrink
    assert len(jury.model_ids) == jury.n_jurors
    assert len(jury.model_family_counts) >= 2  # cross-family diversity
    assert jury.temperature_schedule
    assert jury_ref[0] is jury


def test_build_real_jury_size_1_preserves_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JUDGE_JURY_SIZE", "1")
    pool = _fake_pool()
    registry = _diverse_registry()
    jury_ref: list[Any] = [None]
    build = wa._build_real_jury(pool, registry, jury_ref)
    jury = build(_FakeCase(), _policy())
    assert jury.n_jurors == 1
    # Intensity stays as the rule's pre-downshift choice; only size is capped.


def test_build_real_jury_intensity_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_JURY_SIZE", "5")
    monkeypatch.setenv("JUDGE_JURY_INTENSITY_FLOOR", "single_pass")
    pool = _fake_pool()
    registry = _diverse_registry()
    jury_ref: list[Any] = [None]
    build = wa._build_real_jury(pool, registry, jury_ref)
    jury = build(_FakeCase(), _policy())
    assert jury.intensity == "single_pass"


@dataclass
class _FakeBlackboard:
    results: list[Any] = field(default_factory=list)

    def add_verifier_result(self, r: Any) -> None:
        self.results.append(r)


@dataclass
class _FakeBudget:
    def exhausted(self) -> bool:
        return False


@dataclass
class _FakeCtx:
    budget: _FakeBudget = field(default_factory=_FakeBudget)


def test_run_ddcr_updates_consensus(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_ddcr should write actual_consensus into jury_ref after debate."""
    monkeypatch.setenv("JUDGE_JURY_SIZE", "3")
    pool = _fake_pool()
    registry = _diverse_registry()
    jury_ref: list[Any] = [None]
    build = wa._build_real_jury(pool, registry, jury_ref)
    build(_FakeCase(), _policy())
    assert jury_ref[0] is not None
    assert jury_ref[0].actual_consensus is None

    # Fake run_debate returning two results with known log_lrs → known p.
    from schemas.evidence import VerifierResult, VerifierStatus

    def fake_run_debate(claims, blackboard, ctx, *, jury, participants, **kw):  # noqa: ARG001
        return [
            VerifierResult(
                verifier_id="debate",
                verifier_version="ddcr",
                claim_id="c1",
                status=VerifierStatus.SUPPORTED,
                log_likelihood_ratio=2.0,  # p ≈ 0.88
                evidence_refs=[],
                elapsed_ms=0,
                cost_tokens=0,
                cost_usd=0.0,
                reliability_prior=0.65,
                degraded=False,
            ),
            VerifierResult(
                verifier_id="debate",
                verifier_version="ddcr",
                claim_id="c2",
                status=VerifierStatus.REFUTED,
                log_likelihood_ratio=-2.0,  # p ≈ 0.12
                evidence_refs=[],
                elapsed_ms=0,
                cost_tokens=0,
                cost_usd=0.0,
                reliability_prior=0.65,
                degraded=False,
            ),
        ]

    monkeypatch.setattr(wa, "run_debate", fake_run_debate)

    run_ddcr = wa._make_run_ddcr(pool, jury_ref)
    bb = _FakeBlackboard()
    run_ddcr(["c1", "c2"], bb, _FakeCtx())

    assert len(bb.results) == 2
    assert jury_ref[0].actual_consensus is not None
    # Mean of p ≈ 0.88 and p ≈ 0.12 → ≈ 0.5
    assert 0.45 < jury_ref[0].actual_consensus < 0.55


def test_run_ddcr_skips_with_one_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_JURY_SIZE", "1")
    pool = {"a1": _FakeProvider("a1", "m1")}
    registry = [_diverse_registry()[0]]
    jury_ref: list[Any] = [None]
    build = wa._build_real_jury(pool, registry, jury_ref)
    build(_FakeCase(), _policy())
    run_ddcr = wa._make_run_ddcr(pool, jury_ref)
    bb = _FakeBlackboard()
    run_ddcr(["c1"], bb, _FakeCtx())
    assert bb.results == []


def test_build_verifiers_fanout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Disable the math-CAS append so the test isolates the LLM fan-out logic.
    monkeypatch.setenv("JUDGE_DISABLE_MATH_CAS", "1")
    pool = _fake_pool()
    verifiers = wa._build_verifiers_for_jury(
        default_provider=pool["a1"],
        live_providers=pool,
        jury_model_ids=["a1", "q1", "m1", "z1", "d1"],
        k_fanout=3,
    )
    assert len(verifiers) == 3
    ids = [v.config.verifier_id for v in verifiers]
    assert ids == ["logical-0", "logical-1", "logical-2"]


def test_build_verifiers_appends_math_cas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With math-CAS enabled (default), the fan-out list gains a CAS verifier."""
    monkeypatch.delenv("JUDGE_DISABLE_MATH_CAS", raising=False)
    pool = _fake_pool()
    verifiers = wa._build_verifiers_for_jury(
        default_provider=pool["a1"],
        live_providers=pool,
        jury_model_ids=["a1", "q1", "m1", "z1", "d1"],
        k_fanout=3,
    )
    ids = [v.config.verifier_id for v in verifiers]
    assert ids == ["logical-0", "logical-1", "logical-2", "math_cas"]


def test_build_verifiers_single_default_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JUDGE_DISABLE_MATH_CAS", "1")
    pool = _fake_pool()
    verifiers = wa._build_verifiers_for_jury(
        default_provider=pool["a1"],
        live_providers=pool,
        jury_model_ids=["nonexistent"],
        k_fanout=3,
    )
    assert len(verifiers) == 1


def test_make_judge_runner_refuses_insufficient_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When JUDGE_JURY_SIZE>=3 and the provider pool has only one live
    entry, the factory must raise rather than silently downgrade."""
    monkeypatch.setenv("JUDGE_JURY_SIZE", "5")
    monkeypatch.delenv("BEDROCK_MANTLE_URL", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    # Force _make_provider to return a real-ish single provider by skipping
    # the probe; we also force the registry load to return nothing.
    monkeypatch.setenv("JUDGE_MCP_SKIP_PROVIDER_PROBE", "1")
    monkeypatch.setenv("JUDGE_MCP_PROVIDER_MODEL_ID", "m")
    monkeypatch.setenv("JUDGE_MCP_PROVIDER_REGION", "us-east-1")
    monkeypatch.setattr(wa, "load_provider_registry", lambda: [])

    with pytest.raises(RuntimeError, match="insufficient_providers"):
        wa.make_judge_runner()


def test_build_live_provider_pool_respects_jury_pool_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Populate live providers via the registry path.
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("BEDROCK_MANTLE_URL", "https://mantle.example/v1/chat/completions")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    # Restrict pool to two ids.
    monkeypatch.setenv(
        "JUDGE_JURY_POOL", "claude-opus-latest,mantle-qwen3-coder,nonexistent-id"
    )

    default = _FakeProvider("claude-opus-latest", "us.anthropic.claude-opus-4-7")
    live, filtered = wa._build_live_provider_pool(default)  # type: ignore[arg-type]

    assert set(live.keys()).issubset({"claude-opus-latest", "mantle-qwen3-coder"})
    assert all(str(e["id"]) in live for e in filtered)


def test_build_live_provider_pool_dedups_duplicate_model_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two providers that resolve to the same model_id must not both end up
    in the pool."""
    monkeypatch.delenv("JUDGE_JURY_POOL", raising=False)

    # Craft a default whose model_id collides with a registry entry.
    default = _FakeProvider("bedrock-anthropic", "us.anthropic.claude-opus-4-7-v1:0")

    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("BEDROCK_MANTLE_URL", "https://mantle.example/v1/chat/completions")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")

    live, _ = wa._build_live_provider_pool(default)  # type: ignore[arg-type]

    # The default and `claude-opus-latest` share model_id → only one kept.
    seen_models = [getattr(p, "model_id", None) for p in live.values()]
    assert len(seen_models) == len(set(seen_models))


def test_describe_wiring_reflects_multi_juror_state(
    monkeypatch: pytest.MonkeyPatch, repo_calibration_root: Path
) -> None:
    monkeypatch.setenv("JUDGE_JURY_SIZE", "1")
    monkeypatch.setenv("JUDGE_CALIBRATION_ID", "default-v0")
    monkeypatch.setenv("JUDGE_CALIBRATION_ROOT", str(repo_calibration_root))
    # Don't skip the probe — fail fast on fake creds, fall back to offline stub.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    monkeypatch.delenv("BEDROCK_MANTLE_URL", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    wa.make_judge_runner()
    info = wa.describe_wiring()
    assert info["desired_jury_size"] == 1
    assert info["debate_enabled"] is False
    assert "live_provider_ids" in info
