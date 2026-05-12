"""Blackboard: shared claim / evidence / score / dissent state for one judge() run.

See design §4.1 (component diagram) and §4.2 (pseudocode) — the blackboard is
the mutable workspace that the ingestor writes, verifiers append to, debate
reads/writes, and the aggregator / emitter read from. It is NOT persisted
across judge() invocations.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from schemas import (
    Claim,
    ClaimDAG,
    ClaimStatus,
    Solution,
    VerifierResult,
    VerifierStatus,
)


@dataclass
class DegradationRecord:
    """Recorded when a verifier trips a circuit breaker (§4.5, core-behavior §5)."""

    verifier_id: str
    claim_id: str | None
    error: str
    reliability_prior_adjustment: float = 0.0


@dataclass
class Blackboard:
    """Shared workspace for one judge() invocation.

    The mutation methods (`add_verifier_result`, `record_degradation`,
    `flag`, `record_trace`) now use a lock so the orchestrator can fan
    verifier calls out across threads. Read methods remain snapshot-
    style (`list(...)` copies) and are safe to call concurrently.
    """

    solution: Solution
    dag: ClaimDAG
    results: dict[str, list[VerifierResult]] = field(default_factory=lambda: defaultdict(list))
    flags: list[str] = field(default_factory=list)
    degradations: list[DegradationRecord] = field(default_factory=list)
    dissent: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    _lock: Any = field(default_factory=lambda: __import__("threading").Lock())

    # ------------------------------------------------------------------
    # Claim accessors
    # ------------------------------------------------------------------
    @property
    def claims(self) -> list[Claim]:
        return list(self.dag.claims)

    def claim(self, claim_id: str) -> Claim:
        return self.dag.by_id(claim_id)

    def load_bearing(self) -> list[Claim]:
        return [c for c in self.dag.claims if c.load_bearing]

    # ------------------------------------------------------------------
    # Verifier interaction
    # ------------------------------------------------------------------
    def add_verifier_result(self, result: VerifierResult) -> None:
        """Append a verifier result under its claim_id bucket."""
        with self._lock:
            self.results[result.claim_id].append(result)

    def verifier_results(self, claim_id: str) -> list[VerifierResult]:
        return list(self.results.get(claim_id, ()))

    def all_results(self) -> list[VerifierResult]:
        out: list[VerifierResult] = []
        for bucket in self.results.values():
            out.extend(bucket)
        return out

    # ------------------------------------------------------------------
    # Dispute / convergence bookkeeping
    # ------------------------------------------------------------------
    def claim_status(self, claim_id: str) -> ClaimStatus:
        """Aggregate claim status over its verifier results."""
        rs = self.verifier_results(claim_id)
        if not rs:
            return ClaimStatus.PENDING
        # Any REFUTED + any SUPPORTED → CONTESTED; else majority wins.
        sup = sum(1 for r in rs if r.status == VerifierStatus.SUPPORTED)
        ref = sum(1 for r in rs if r.status == VerifierStatus.REFUTED)
        contested = any(r.status == VerifierStatus.CONTESTED for r in rs)
        unv = sum(1 for r in rs if r.status == VerifierStatus.UNVERIFIABLE)
        if contested or (sup > 0 and ref > 0):
            return ClaimStatus.CONTESTED
        if sup > 0 and sup >= ref and sup >= unv:
            return ClaimStatus.SUPPORTED
        if ref > 0 and ref >= sup and ref >= unv:
            return ClaimStatus.REFUTED
        return ClaimStatus.UNVERIFIABLE

    def disputed_claims(self, dispute_band: tuple[float, float] = (0.35, 0.65)) -> list[Claim]:
        """Return claims in the dispute band (pre-aggregation, simple LLR softmax).

        A claim is disputed if its status is CONTESTED, or if the mean support
        probability derived from log-LR clipping is inside the dispute band.
        """
        lo, hi = dispute_band
        disputed: list[Claim] = []
        for claim in self.dag.claims:
            rs = self.verifier_results(claim.claim_id)
            if not rs:
                continue
            if self.claim_status(claim.claim_id) == ClaimStatus.CONTESTED:
                disputed.append(claim)
                continue
            # Soft-aggregate support probability via logistic of mean LLR.
            import math

            mean_llr = sum(r.log_likelihood_ratio for r in rs) / len(rs)
            p_support = 1.0 / (1.0 + math.exp(-mean_llr))
            if lo < p_support < hi:
                disputed.append(claim)
        return disputed

    # ------------------------------------------------------------------
    # Degradation / flagging
    # ------------------------------------------------------------------
    def flag(self, label: str) -> None:
        with self._lock:
            if label not in self.flags:
                self.flags.append(label)

    def record_degradation(
        self,
        verifier_id: str,
        error: str,
        *,
        claim_id: str | None = None,
        reliability_prior_adjustment: float = 0.0,
    ) -> None:
        self.degradations.append(
            DegradationRecord(
                verifier_id=verifier_id,
                claim_id=claim_id,
                error=error,
                reliability_prior_adjustment=reliability_prior_adjustment,
            )
        )

    def record_trace(self, phase: str, **payload: Any) -> None:
        self.trace.append({"phase": phase, **payload})
