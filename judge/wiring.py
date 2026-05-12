"""Thin reference wiring for judge.orchestrator.judge().

Purpose
-------
Give the MCP server (`judge.mcp_server`) something real to invoke out-of-the-
box, without shipping full production wiring (provider router, verifier
registry, profile→Policy mapper, calibration loader — all tracked for follow-
up).

Behavior
--------
When no calibration bundle is installed (the default for a fresh clone),
`make_judge_runner()` assembles a pipeline that:
  * ingests + decomposes the artifact (decomposer falls back to the built-in
    `_degenerate_dag` single-claim path since the mock provider raises);
  * runs zero verifiers;
  * short-circuits aggregate / verdict_head / explain to minimal stubs;
  * emits a real, hash-chained Verdict via `judge.emitter.emit()` with
    `abstention.reason = calibration_missing` (an enumerated reason in the
    closed set — see `schemas/verdict.py:37`).

Callers that need real verification logic should override via
`JUDGE_MCP_WIRE_PY=module:factory` on the MCP server — the same convention as
`JUDGE_CANARY_WIRE_PY` in `scripts/canary_eval.py`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import yaml

from judge.memory import VerdictMemory
from judge.orchestrator import Budget, Policy, judge
from judge.providers.base import (
    Capability,
    Completion,
    HealthStatus,
    LLMProvider,
    Message,
)
from judge import emitter as _emitter
from schemas import (
    AbstentionReason,
    AbstentionReport,
    ConstructionRationale,
    Jury,
)
from schemas.jury import CaseDescriptor
from schemas.solution import ArtifactType

_PROFILES_DIR = Path(__file__).resolve().parents[1] / "config" / "profiles"
_VALID_PROFILES = {
    "quick_screen",
    "standard_research",
    "engineering",
    "math_proof",
    "safety_critical",
}

WIRING_STATUS = "thin_reference"


# =============================================================================
# Minimal LLMProvider — raises on complete so decomposer degrades to a
# single-claim DAG. No network, no fixtures.
# =============================================================================
class _OfflineStubProvider(LLMProvider):
    provider_id = "offline-stub"
    model_id = "offline-stub-v0"

    def complete(
        self,
        messages: list[Message],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 4096,
        tool_registry: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Completion:
        raise RuntimeError(
            "offline stub provider: configure JUDGE_MCP_WIRE_PY to swap in a "
            "real provider"
        )

    def get_logprobs(self, messages: list[Message], candidate: str) -> float | None:
        return None

    def health_check(self) -> HealthStatus:
        return HealthStatus(ok=True, provider_id=self.provider_id, model_id=self.model_id)

    def supports(self, capability: Capability) -> bool:
        return False


# =============================================================================
# Stub aggregate / verdict_head / explain — produce minimal valid objects so
# `judge.emitter.emit()` can still compute a verdict_hash.
# =============================================================================
def _stub_aggregate(blackboard: Any, policy: Policy) -> list:
    return []


def _stub_verdict_head(axis_scores: list, meta: dict) -> tuple[None, AbstentionReport]:
    return None, AbstentionReport(
        recommended=True,
        reason=AbstentionReason.CALIBRATION_MISSING,
        rendered=None,
        context={"wiring": WIRING_STATUS, "reason_detail": "no calibration bundle loaded"},
    )


def _stub_explain(solution, blackboard, axis_scores, verdict_core, abstention, policy):
    # emit()'s _default_rationale handles None.
    return None


def _stub_build_jury(case: CaseDescriptor, policy: Policy) -> Jury:
    """Minimal Jury — avoids loading config/providers.yaml (which would need
    KMS-ready registry)."""
    return Jury(
        n_jurors=1,
        intensity="single_pass",
        consensus_threshold=0.5,
        model_diversity_constraint={"families_required": 0},
        diversity_score=0.0,
        temperature_schedule=[0.0],
        model_ids=[_OfflineStubProvider.model_id],
        model_family_counts={"offline": 1},
        actual_consensus=None,
        construction_rationale=ConstructionRationale(
            case_descriptor=case,
            triggering_rule="thin_reference_stub",
            downshifts_applied=[f"wiring={WIRING_STATUS}"],
        ),
    )


# =============================================================================
# Profile → Policy mapping (minimal — only fields that exist on Policy)
# =============================================================================
def _load_profile(name: str) -> dict[str, Any]:
    if name not in _VALID_PROFILES:
        raise ValueError(f"unknown profile {name!r}; valid: {sorted(_VALID_PROFILES)}")
    path = _PROFILES_DIR / f"{name}.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _policy_from_profile(profile_name: str) -> Policy:
    cfg = _load_profile(profile_name)
    dispute = cfg.get("dispute_band") or {}
    lo = float(dispute.get("lower", 0.35))
    hi = float(dispute.get("upper", 0.65))
    return Policy(
        policy_id=profile_name,
        calibration_set_id=os.environ.get("JUDGE_CALIBRATION_ID", "missing"),
        dispute_band=(lo, hi),
        max_debate_rounds=int(cfg.get("max_debate_rounds", 2)),
        k_cases=int(cfg.get("k_cases", 5)),
        budget_tier=str(cfg.get("budget_tier", "standard")),
        novelty_weight=float(cfg.get("novelty_weight", 0.1)),
        allow_network=False,
        disclosure_tier=str(cfg.get("disclosure_tier", "operator")),
    )


def _artifact_type(label: str | None) -> ArtifactType:
    if not label:
        return ArtifactType.PROSE
    try:
        return ArtifactType(label.lower())
    except ValueError:
        return ArtifactType.PROSE


# =============================================================================
# Public factory
# =============================================================================
def make_judge_runner() -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return `run(request) -> verdict_dict`.

    `request` fields (all strings unless noted):
      artifact           — the raw artifact text (required)
      profile            — profile name (default: standard_research)
      artifact_type      — one of ArtifactType (default: prose)
      submission_id      — opaque submitter id (default: generated)
      tenant_id          — tenant id (default: default)
      adversarial_flag   — bool (default: False)
    """
    provider = _OfflineStubProvider()
    memory = VerdictMemory(
        path=Path(os.environ.get("JUDGE_MEMORY_PATH", "./.state/verdicts.jsonl"))
    )

    def run(request: dict[str, Any]) -> dict[str, Any]:
        artifact = request.get("artifact")
        if not artifact or not isinstance(artifact, str):
            raise ValueError("'artifact' must be a non-empty string")

        profile_name = str(request.get("profile") or "standard_research")
        policy = _policy_from_profile(profile_name)
        budget = Budget(token_budget=250_000)

        verdict = judge(
            raw_artifact=artifact,
            artifact_type=_artifact_type(request.get("artifact_type")),
            submission_id=str(request.get("submission_id") or f"sub_{os.urandom(4).hex()}"),
            tenant_id=str(request.get("tenant_id") or "default"),
            provider=provider,
            verifiers=[],
            policy=policy,
            budget=budget,
            memory=memory,
            build_jury=_stub_build_jury,
            aggregate=_stub_aggregate,
            verdict_head_infer=_stub_verdict_head,
            explain=_stub_explain,
            emit=_emitter.emit,
            adversarial_flag=bool(request.get("adversarial_flag", False)),
        )
        # Idempotency cache may return a pre-serialized dict.
        if isinstance(verdict, dict):
            return verdict
        return verdict.model_dump(mode="json")

    return run


def describe_wiring() -> dict[str, Any]:
    """Cheap introspection for `judge_status()` MCP tool."""
    return {
        "wiring": WIRING_STATUS,
        "calibration_id": os.environ.get("JUDGE_CALIBRATION_ID"),
        "verifiers": [],
        "provider": _OfflineStubProvider.provider_id,
        "note": (
            "Graceful-abstention path. Swap JUDGE_MCP_WIRE_PY=module:factory "
            "to install production wiring."
        ),
    }
