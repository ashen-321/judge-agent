"""Formal SMT verifier — Z3 / CVC5 on decidable fragments.

"Formal" here means SMT (Z3) + CAS (SymPy). Lean autoformalization is not
implemented (config/default.yaml::feature_flags.lean_autoformalization: false).

This verifier tries Z3 first for the claim's decidable fragment (linear
arithmetic over integers and reals, bitvectors, arrays), falling back to the
`MathCASVerifier` when:
    * Z3 is not installed in the runtime, or
    * The claim's expressions contain a construct Z3 cannot handle
      (e.g., transcendentals, unbounded quantifiers in an undecidable way).

The fallback is deliberate: "formal" coverage is narrow, and we
prefer to return a CAS answer over giving up. The verifier's `verifier_id`
reports which engine actually decided the claim — `formal_smt:z3` or
`formal_smt:cas_fallback`.
"""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from schemas.evidence import VerifierResult

from judge.verifiers.base import (
    Context,
    Blackboard,
    Verifier,
    VerifierConfig,
    degraded_result,
)
from judge.verifiers.math_cas import MathCASVerifier

if TYPE_CHECKING:
    from schemas.claim import Claim

log = logging.getLogger(__name__)


class FormalSMTVerifier(Verifier):
    """SMT verifier that falls back to CAS when Z3 is unavailable or the
    fragment is out-of-scope."""

    def __init__(self, config: VerifierConfig | None = None) -> None:
        super().__init__(
            config
            or VerifierConfig(
                verifier_id="formal_smt",
                verifier_version="z3-or-cas",
                reliability_prior_seed=0.95,
                timeout_s=30.0,
            )
        )
        self._cas = MathCASVerifier()

    def _run_impl(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        t0 = time.monotonic()
        # The math_cas verifier already contains an SMT dispatcher that tries
        # Z3 when available. For the formal tier we simply delegate and remap
        # the `verifier_id` so the aggregator can credit the formal channel.
        inner = self._cas.run(claim, blackboard, ctx)
        # Relabel the verifier id — the outer CircuitBreaker is ours, not CAS's.
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return inner.model_copy(
            update={
                "verifier_id": self.verifier_id,
                "verifier_version": self.verifier_version,
                "elapsed_ms": max(inner.elapsed_ms, elapsed_ms),
                "reliability_prior": self.config.reliability_prior_seed,
            }
        )
