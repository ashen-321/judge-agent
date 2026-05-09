"""Feasibility simulator — resource/timeline accounting.

Design §5.1 Axis 5 "Feasibility": does the proposal fit declared resources?
Verifies claims by comparing `declared_constraints` on the Solution object
with declared costs inside the claim text.

Supported claim shapes for the MVP stub:
    * "requires N <resource>" / "N <resource> needed" — N is parsed as a
      number with optional SI multiplier (k, M, G).
    * "within T <time_unit>" — numeric-in-unit duration.
Multiple such clauses may appear; we sum them and compare against the
aggregate declared budget.

This is deliberately arithmetic-only. A production simulator would model
hardware throughput, queueing, dependency graphs, and calendar time —
noted as §5.1's "Pitfalls: Optimistic resource estimates."
"""
from __future__ import annotations

import logging
import math
import re
import time
from typing import TYPE_CHECKING, Any

from schemas.evidence import VerifierResult, VerifierStatus

from judge.verifiers.base import (
    Context,
    Blackboard,
    Verifier,
    VerifierConfig,
    degraded_result,
)

if TYPE_CHECKING:
    from schemas.claim import Claim

log = logging.getLogger(__name__)

_MULT = {"k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12}
_TIME = {
    "s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0,
    "m": 60.0, "min": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "d": 86400.0, "day": 86400.0, "days": 86400.0,
    "w": 604800.0, "week": 604800.0, "weeks": 604800.0,
}
_RESOURCE_RE = re.compile(
    r"(?P<n>\d+(?:\.\d+)?)\s*(?P<mult>[kKmMgGtT])?\s*(?P<unit>[A-Za-z\-_]+)",
)
_DURATION_RE = re.compile(
    r"within\s+(?P<n>\d+(?:\.\d+)?)\s*(?P<unit>[A-Za-z]+)",
    re.IGNORECASE,
)


def _parse_number(n: str, mult: str | None) -> float:
    val = float(n)
    if mult:
        val *= _MULT.get(mult.lower(), 1.0)
    return val


class SimulatorVerifier(Verifier):
    """Arithmetic-only feasibility simulator.

    `declared_constraints` is a dict on the Solution (see schemas/solution.py).
    We treat keys like 'compute_flops', 'gpu_hours', 'wall_clock_seconds' as
    the aggregate budget, and try to total the per-claim requirements against
    those keys.
    """

    def __init__(self, config: VerifierConfig | None = None) -> None:
        super().__init__(
            config
            or VerifierConfig(
                verifier_id="simulator",
                verifier_version="arith-stub-v1",
                reliability_prior_seed=0.60,
                timeout_s=2.0,
            )
        )

    def _run_impl(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        t0 = time.monotonic()
        declared = self._fetch_declared_constraints(ctx)
        if not declared:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error="no_declared_constraints",
            )

        required = self._parse_required(claim.text)
        duration_s = self._parse_duration(claim.text)
        if duration_s is not None:
            required["wall_clock_seconds"] = required.get("wall_clock_seconds", 0.0) + duration_s

        if not required:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error="no_parseable_requirements",
            )

        over_budget: list[tuple[str, float, float]] = []
        fit_ratios: list[float] = []
        for key, req in required.items():
            declared_val = declared.get(key)
            if declared_val is None:
                continue
            if req > declared_val:
                over_budget.append((key, req, declared_val))
            else:
                fit_ratios.append(req / max(declared_val, 1e-9))

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if over_budget:
            worst = max(over_budget, key=lambda x: x[1] / max(x[2], 1e-9))
            return VerifierResult(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                status=VerifierStatus.REFUTED,
                log_likelihood_ratio=-math.log(20.0),
                evidence_refs=[],
                elapsed_ms=elapsed_ms,
                reliability_prior=self.config.reliability_prior_seed,
                degraded=False,
                error=f"over_budget:{worst[0]}={worst[1]:.3g}>{worst[2]:.3g}",
            )
        if not fit_ratios:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=elapsed_ms,
                error="no_overlapping_keys",
            )
        log_lr = math.log(1.0 + (1.0 - min(fit_ratios))) + math.log(1.5)
        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=VerifierStatus.SUPPORTED,
            log_likelihood_ratio=log_lr,
            evidence_refs=[],
            elapsed_ms=elapsed_ms,
            reliability_prior=self.config.reliability_prior_seed,
            degraded=False,
        )

    @staticmethod
    def _fetch_declared_constraints(ctx: Context) -> dict[str, Any]:
        bb_sol = getattr(ctx, "solution", None) or getattr(ctx.policy, "solution", None)
        if bb_sol is None:
            return {}
        declared = getattr(bb_sol, "declared_constraints", None) or {}
        return {k: float(v) for k, v in declared.items() if isinstance(v, (int, float))}

    @staticmethod
    def _parse_required(text: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for m in _RESOURCE_RE.finditer(text):
            unit = m.group("unit").lower()
            if unit in _TIME:
                continue  # durations handled separately
            val = _parse_number(m.group("n"), m.group("mult"))
            out[unit] = out.get(unit, 0.0) + val
        return out

    @staticmethod
    def _parse_duration(text: str) -> float | None:
        m = _DURATION_RE.search(text)
        if not m:
            return None
        unit = m.group("unit").lower()
        mult = _TIME.get(unit)
        if mult is None:
            return None
        return float(m.group("n")) * mult
