"""DDCR — Debate over Decomposed Claims with Retrieval.

On disputed claims, run two diverse model families in
pre-registered adversarial roles, feeding retrieval-grounded rebuttals to a
judge model. The number of rounds comes from `Jury.intensity`:
    single_pass        → 0 rounds (no debate)
    one_round_debate   → 1 round
    N_round_DDCR(N)    → N rounds

Only CONTESTED claims (or SUPPORTED/REFUTED with near-zero log-LR) are sent
to debate — the orchestrator's `while not convergence(blackboard, policy)` loop.

We do NOT re-implement the claim graph here; we operate on a list of claims
and a `LLMProvider` factory producing the adversarial agents. The orchestrator
(cluster A) decides when to call us and how to route the updates.

This module:
    1. Builds three prompts (adversary_a, adversary_b, judge).
    2. Runs N rounds; each round: A proposes a critique, B proposes a defense,
       both quote from a supplied retrieval context if given. Judge scores.
    3. Emits a list of updated `VerifierResult`s (one per claim x debate
       round's final judge decision).

Non-negotiable invariants:
    * Budget check on every round — the orchestrator's Context carries the
      budget state; we consult it and yield a degraded result when exhausted.
    * No verifier raises out of `run_debate`; errors become `degraded=True`
      results.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from judge.providers.base import LLMProvider, Message
from judge.verifiers.base import clip_log_lr, degraded_result
from schemas.evidence import VerifierResult, VerifierStatus

if TYPE_CHECKING:
    from schemas.claim import Claim
    from schemas.jury import Jury

log = logging.getLogger(__name__)


_A_SYSTEM = (
    "You are Adversary A. Argue that the claim is NOT adequately supported. "
    "Be rigorous, cite concrete defects, and quote only the provided context. "
    "Output JSON: {\"critique\": str, \"support_probability\": 0..1}."
)
_B_SYSTEM = (
    "You are Adversary B. Argue that the claim IS adequately supported. "
    "Rebut Adversary A's critique with specific references. "
    "Output JSON: {\"defense\": str, \"support_probability\": 0..1}."
)
_J_SYSTEM = (
    "You are the Judge. Weigh both adversaries' arguments against the retrieval "
    "context. Decide whether the claim is SUPPORTED, REFUTED, or CONTESTED. "
    "Output JSON: {\"decision\": \"supported\"|\"refuted\"|\"contested\", "
    "\"support_probability\": 0..1, \"rationale\": str}."
)


_INTENSITY_ROUNDS: dict[str, int] = {
    "single_pass": 0,
    "one_round_debate": 1,
    "N_round_DDCR(2)": 2,
    "N_round_DDCR(3)": 3,
}


@dataclass
class DebateParticipants:
    """The three LLM roles required to run DDCR on one claim."""

    adversary_a: LLMProvider
    adversary_b: LLMProvider
    judge: LLMProvider


@dataclass
class DebateTranscript:
    claim_id: str
    rounds: list[dict[str, Any]]
    final_decision: str  # "supported" | "refuted" | "contested"
    final_support_probability: float
    cost_tokens: int
    cost_usd: float


def rounds_for_intensity(intensity: str) -> int:
    return _INTENSITY_ROUNDS.get(intensity, 0)


def run_debate(
    claims: list["Claim"],
    blackboard: Any,  # Blackboard — duck-typed
    ctx: Any,  # Context — duck-typed
    jury: "Jury",
    participants: DebateParticipants,
    *,
    retrieval_context_for: callable | None = None,
) -> list[VerifierResult]:
    """Run DDCR across the disputed `claims`. Returns one VerifierResult per claim.

    If `retrieval_context_for(claim)` is provided, its output (a list of text
    snippets) is included in every round's prompt. Otherwise, the adversaries
    only see the claim text.
    """
    n_rounds = rounds_for_intensity(jury.intensity)
    results: list[VerifierResult] = []
    verifier_id = "debate"
    verifier_version = f"ddcr-{jury.intensity}"

    for claim in claims:
        if _budget_exhausted(ctx):
            results.append(
                degraded_result(
                    verifier_id=verifier_id,
                    verifier_version=verifier_version,
                    claim_id=claim.claim_id,
                    reliability_prior=0.55,
                    elapsed_ms=0,
                    error="budget_exhausted",
                )
            )
            continue
        if n_rounds == 0:
            # single_pass → no debate; return a no-op degraded result so the
            # caller can still attribute the run to this module.
            results.append(
                degraded_result(
                    verifier_id=verifier_id,
                    verifier_version=verifier_version,
                    claim_id=claim.claim_id,
                    reliability_prior=0.55,
                    elapsed_ms=0,
                    error="single_pass_no_debate",
                )
            )
            continue

        try:
            transcript = _run_single_claim(
                claim=claim,
                n_rounds=n_rounds,
                participants=participants,
                retrieval_context_for=retrieval_context_for,
                ctx=ctx,
            )
        except Exception as e:  # noqa: BLE001 — degrade, never fail
            log.exception("debate_exception", extra={"claim": claim.claim_id})
            results.append(
                degraded_result(
                    verifier_id=verifier_id,
                    verifier_version=verifier_version,
                    claim_id=claim.claim_id,
                    reliability_prior=0.55,
                    elapsed_ms=0,
                    error=f"{type(e).__name__}:{e}",
                )
            )
            continue

        results.append(_transcript_to_result(verifier_id, verifier_version, transcript))
    return results


def _budget_exhausted(ctx: Any) -> bool:
    budget = getattr(ctx, "budget", None)
    if budget is None:
        return False
    if hasattr(budget, "exhausted"):
        return bool(budget.exhausted())
    return False


def _run_single_claim(
    *,
    claim: "Claim",
    n_rounds: int,
    participants: DebateParticipants,
    retrieval_context_for: callable | None,
    ctx: Any,
) -> DebateTranscript:
    t0 = time.monotonic()
    rounds: list[dict[str, Any]] = []
    total_tokens = 0
    total_cost = 0.0

    ctx_snippets: list[str] = []
    if retrieval_context_for is not None:
        try:
            ctx_snippets = list(retrieval_context_for(claim)) or []
        except Exception as e:  # noqa: BLE001
            log.warning("retrieval_context_failed:%s", e)
            ctx_snippets = []

    prior_a_critique = ""
    prior_b_defense = ""

    for round_idx in range(n_rounds):
        if _budget_exhausted(ctx):
            break

        a_msg = [
            Message(role="system", content=_A_SYSTEM),
            Message(role="user", content=_render_prompt(claim.text, ctx_snippets, prior_b_defense)),
        ]
        a_done = participants.adversary_a.complete(a_msg, schema={"type": "object"},
                                                    temperature=0.3, max_tokens=512)
        total_tokens += a_done.tokens_in + a_done.tokens_out
        total_cost += a_done.cost_usd
        a_obj = _safe_json(a_done.text) or {}

        b_msg = [
            Message(role="system", content=_B_SYSTEM),
            Message(
                role="user",
                content=_render_prompt(
                    claim.text, ctx_snippets, a_obj.get("critique", prior_a_critique)
                ),
            ),
        ]
        b_done = participants.adversary_b.complete(b_msg, schema={"type": "object"},
                                                    temperature=0.3, max_tokens=512)
        total_tokens += b_done.tokens_in + b_done.tokens_out
        total_cost += b_done.cost_usd
        b_obj = _safe_json(b_done.text) or {}

        prior_a_critique = a_obj.get("critique", "")
        prior_b_defense = b_obj.get("defense", "")

        rounds.append(
            {
                "round": round_idx + 1,
                "a": a_obj,
                "b": b_obj,
                "a_tokens": a_done.tokens_in + a_done.tokens_out,
                "b_tokens": b_done.tokens_in + b_done.tokens_out,
            }
        )

    j_msg = [
        Message(role="system", content=_J_SYSTEM),
        Message(
            role="user",
            content=_render_judge_prompt(claim.text, ctx_snippets, rounds),
        ),
    ]
    j_done = participants.judge.complete(j_msg, schema={"type": "object"},
                                          temperature=0.0, max_tokens=512)
    total_tokens += j_done.tokens_in + j_done.tokens_out
    total_cost += j_done.cost_usd
    j_obj = _safe_json(j_done.text) or {}
    decision = str(j_obj.get("decision", "contested")).lower()
    if decision not in ("supported", "refuted", "contested"):
        decision = "contested"
    try:
        p = float(j_obj.get("support_probability", 0.5))
    except (TypeError, ValueError):
        p = 0.5
    p = min(max(p, 0.0), 1.0)

    return DebateTranscript(
        claim_id=claim.claim_id,
        rounds=rounds,
        final_decision=decision,
        final_support_probability=p,
        cost_tokens=total_tokens,
        cost_usd=total_cost,
    )


def _render_prompt(claim_text: str, ctx_snippets: list[str], opponent_text: str) -> str:
    lines = [f"Claim: {claim_text}"]
    if ctx_snippets:
        lines.append("Context snippets:")
        for s in ctx_snippets[:5]:
            lines.append(f"- {s}")
    if opponent_text:
        lines.append(f"Opponent said: {opponent_text}")
    lines.append("Respond ONLY with the schema JSON.")
    return "\n".join(lines)


def _render_judge_prompt(claim_text: str, ctx_snippets: list[str], rounds: list[dict[str, Any]]) -> str:
    lines = [f"Claim: {claim_text}"]
    if ctx_snippets:
        lines.append("Context:")
        lines.extend(f"- {s}" for s in ctx_snippets[:5])
    for r in rounds:
        lines.append(f"Round {r['round']} A: {r['a'].get('critique', '')}")
        lines.append(f"Round {r['round']} B: {r['b'].get('defense', '')}")
    lines.append("Respond ONLY with the schema JSON.")
    return "\n".join(lines)


def _safe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (ValueError, TypeError):
            return None
    return None


def _transcript_to_result(
    verifier_id: str,
    verifier_version: str,
    transcript: DebateTranscript,
) -> VerifierResult:
    # Map the judge's support probability to a log-LR centered at 0 when p=0.5.
    p = min(max(transcript.final_support_probability, 1e-3), 1.0 - 1e-3)
    log_lr = clip_log_lr(math.log(p / (1.0 - p)))
    status_map = {
        "supported": VerifierStatus.SUPPORTED,
        "refuted": VerifierStatus.REFUTED,
        "contested": VerifierStatus.CONTESTED,
    }
    status = status_map.get(transcript.final_decision, VerifierStatus.CONTESTED)
    return VerifierResult(
        verifier_id=verifier_id,
        verifier_version=verifier_version,
        claim_id=transcript.claim_id,
        status=status,
        log_likelihood_ratio=log_lr,
        evidence_refs=[],
        elapsed_ms=0,
        cost_tokens=transcript.cost_tokens,
        cost_usd=transcript.cost_usd,
        reliability_prior=0.65,
        degraded=False,
    )
