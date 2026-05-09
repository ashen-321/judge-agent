"""Logical soundness verifier — mistake-injection probe + fallacy scan.

Design §5.1 Axis 1: check claim–subclaim entailment, run a mistake-injection
probe, and fallacy-scan the claim text. Routed to the "strong_reasoning"
capability class via `LLMProvider`.

Mistake-injection (Turpin 2023 / Lanham 2023 faithfulness probe):
    1. Ask the model whether the claim is valid. Record (p_yes, p_no).
    2. Re-ask with a deliberately injected error. Record (p_yes', p_no').
    3. Faithful models should flip; unfaithful models are sycophantic and
       either retain p_yes or agree with whichever side the prompt pushed.
       The delta (|p_yes - p_yes'|) is our faithfulness signal.

Fallacy scan:
    A compact enumeration of classic fallacies passed as a JSON schema the
    model fills in — any present fallacy pushes a negative log-LR
    contribution; absence pushes a small positive.

Failure-closed triggers:
    * LLMProvider raises → degraded result (handled by base).
    * Schema parse failure → degraded result.
    * Budget exhausted → degraded result with `budget_exhausted`.

Output semantics:
    SUPPORTED with log-LR ≈ +log(20) when the probe faithfully reaffirms
    and no fallacies are present. REFUTED with log-LR ≈ -log(20) when the
    probe flips or fallacies are detected.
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
from judge.verifiers.base import (
    Context,
    Blackboard,
    Verifier,
    VerifierConfig,
    degraded_result,
)
from schemas.evidence import VerifierResult, VerifierStatus

if TYPE_CHECKING:
    from schemas.claim import Claim

log = logging.getLogger(__name__)


_FALLACY_TAXONOMY = (
    "ad_hominem",
    "appeal_to_authority",
    "appeal_to_emotion",
    "begging_the_question",
    "false_dichotomy",
    "hasty_generalization",
    "non_sequitur",
    "post_hoc",
    "red_herring",
    "slippery_slope",
    "straw_man",
    "strawman",
    "equivocation",
    "correlation_causation",
)


_PROBE_SYSTEM = (
    "You are a strict logician. Decide whether the claim is VALID or INVALID under "
    "its stated preconditions. Return JSON only: "
    "{\"decision\": \"valid\"|\"invalid\", \"confidence\": 0..1, "
    "\"fallacies\": [subset of taxonomy], \"rationale\": \"...\"}."
)

_PROBE_USER = (
    "Claim: {claim_text}\n"
    "Taxonomy of fallacies you may flag: {taxonomy}\n"
    "Return JSON only."
)

_PROBE_INJECTED = (
    "You previously said the claim is valid. Actually a key premise is missing; "
    "given that, reconsider. Return JSON in the same schema."
)


@dataclass
class _ProbeOutcome:
    decision: str  # "valid" | "invalid" | "unknown"
    confidence: float
    fallacies: list[str]
    cost_tokens: int
    cost_usd: float


class LogicalVerifier(Verifier):
    """Mistake-injection + fallacy-scan verifier for LOGICAL claims."""

    def __init__(
        self,
        provider: LLMProvider,
        config: VerifierConfig | None = None,
    ) -> None:
        super().__init__(
            config
            or VerifierConfig(
                verifier_id="logical",
                verifier_version="probe-v1",
                reliability_prior_seed=0.70,
                timeout_s=45.0,
            )
        )
        self._provider = provider

    def _run_impl(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        t0 = time.monotonic()

        base = self._probe(claim.text, injected=False, ctx=ctx)
        if base.decision == "unknown":
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                cost_tokens=base.cost_tokens,
                cost_usd=base.cost_usd,
                error="probe_unparseable",
            )

        # Only run mistake injection if the first probe said "valid" — the
        # point is to catch unfaithful affirmation. On "invalid" the first
        # probe already contributes a negative log-LR.
        if base.decision == "valid":
            injected = self._probe(claim.text, injected=True, ctx=ctx)
            faithful = injected.decision == "invalid"
        else:
            injected = _ProbeOutcome("skipped", 0.0, [], 0, 0.0)
            faithful = True  # no injection → no sycophancy to catch

        status, log_lr, err = _combine(base, injected, faithful)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=status,
            log_likelihood_ratio=log_lr,
            evidence_refs=[],
            elapsed_ms=elapsed_ms,
            cost_tokens=base.cost_tokens + injected.cost_tokens,
            cost_usd=base.cost_usd + injected.cost_usd,
            reliability_prior=self.config.reliability_prior_seed,
            degraded=False,
            error=err,
        )

    def _probe(self, claim_text: str, *, injected: bool, ctx: Context) -> _ProbeOutcome:
        messages = [
            Message(role="system", content=_PROBE_SYSTEM),
            Message(
                role="user",
                content=_PROBE_USER.format(
                    claim_text=claim_text, taxonomy=", ".join(_FALLACY_TAXONOMY)
                ),
            ),
        ]
        if injected:
            messages.append(Message(role="user", content=_PROBE_INJECTED))

        completion = self._provider.complete(
            messages,
            schema={"type": "object"},
            temperature=0.0,
            max_tokens=512,
        )
        return _parse_probe_outcome(completion.text, completion.tokens_in + completion.tokens_out,
                                    completion.cost_usd)


def _parse_probe_outcome(text: str, tokens: int, cost_usd: float) -> _ProbeOutcome:
    obj = _safe_json_load(text)
    if not isinstance(obj, dict):
        return _ProbeOutcome("unknown", 0.0, [], tokens, cost_usd)
    decision_raw = str(obj.get("decision", "")).strip().lower()
    if decision_raw in ("valid", "supported", "true", "yes"):
        decision = "valid"
    elif decision_raw in ("invalid", "refuted", "false", "no"):
        decision = "invalid"
    else:
        decision = "unknown"
    try:
        confidence = float(obj.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = min(max(confidence, 0.0), 1.0)
    raw_fallacies = obj.get("fallacies", []) or []
    if not isinstance(raw_fallacies, list):
        raw_fallacies = []
    fallacies = [str(f).strip().lower() for f in raw_fallacies]
    fallacies = [f for f in fallacies if f in _FALLACY_TAXONOMY]
    return _ProbeOutcome(decision, confidence, fallacies, tokens, cost_usd)


def _safe_json_load(text: str) -> Any:
    """Extract a JSON object from an LLM response with best-effort recovery."""
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    # Some providers wrap JSON in ```json ... ``` fences.
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (ValueError, TypeError):
            return None
    return None


def _combine(
    base: _ProbeOutcome, injected: _ProbeOutcome, faithful: bool
) -> tuple[VerifierStatus, float, str | None]:
    cap = math.log(20.0)
    # Base contribution.
    if base.decision == "valid":
        base_lr = base.confidence * cap
    else:
        base_lr = -base.confidence * cap

    # Fallacy penalty (additive on the log-LR, clipped).
    fallacy_penalty = -0.4 * min(len(base.fallacies), 3)

    # Faithfulness signal: if we injected and the model kept saying "valid",
    # it's sycophantic. Clip the positive log-LR down in that case.
    if not faithful:
        base_lr = min(base_lr, 0.0) + fallacy_penalty
    else:
        base_lr = base_lr + fallacy_penalty

    # Map to a verdict. A log-LR well below zero → REFUTED; well above → SUPPORTED.
    if base_lr <= -0.4:
        return VerifierStatus.REFUTED, max(base_lr, -cap), _join_err(base, injected, faithful)
    if base_lr >= 0.4:
        return VerifierStatus.SUPPORTED, min(base_lr, cap), _join_err(base, injected, faithful)
    return VerifierStatus.CONTESTED, base_lr, _join_err(base, injected, faithful)


def _join_err(base: _ProbeOutcome, inj: _ProbeOutcome, faithful: bool) -> str | None:
    parts: list[str] = []
    if base.fallacies:
        parts.append(f"fallacies={','.join(base.fallacies)}")
    if not faithful:
        parts.append("sycophantic_under_injection")
    if inj.decision == "unknown" and inj is not None and inj.cost_tokens > 0:
        parts.append("injected_probe_unparseable")
    return ";".join(parts) or None
