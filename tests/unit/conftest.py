"""Shared fixtures for cluster-B unit tests.

Provides minimal stubs for `Context`, `Blackboard`, `Claim`, and a policy
object — enough for the verifier/jury/debate unit tests to run without
pulling in cluster-A infrastructure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pytest

from schemas.claim import Claim, ClaimType
from schemas.evidence import VerifierResult
from schemas.provenance import SubmissionProvenance


@dataclass
class _StubBudget:
    token_cap: int = 1_000_000
    used: int = 0

    def exhausted(self) -> bool:
        return self.used >= self.token_cap


@dataclass
class _StubPolicy:
    max_jurors: int = 11
    max_debate_rounds: int = 3
    requires_network: bool = False
    hard_no_network: bool = True


@dataclass
class _StubSolution:
    declared_constraints: dict[str, Any] = field(default_factory=dict)


@dataclass
class StubContext:
    trace_id: str = "trace-test"
    budget: _StubBudget = field(default_factory=_StubBudget)
    policy: _StubPolicy = field(default_factory=_StubPolicy)
    retrieval_snapshot_id: str | None = None
    solution: _StubSolution | None = None


@dataclass
class StubBlackboard:
    _evidence: dict[str, list[VerifierResult]] = field(default_factory=dict)
    _dissent: list[tuple[str, str]] = field(default_factory=list)

    def evidence(self, claim_id: str) -> list[VerifierResult]:
        return self._evidence.get(claim_id, [])

    def dissent(self, claim_id: str, note: str) -> None:
        self._dissent.append((claim_id, note))

    def disputed_claims(self) -> list[Claim]:
        return []


def _provenance() -> SubmissionProvenance:
    return SubmissionProvenance(
        submission_id="sub-test",
        tenant_id="tnt-test",
        submission_ts=datetime.utcnow(),
        origin_hash="sha256:" + "0" * 64,
    )


def make_claim(text: str, *, claim_type: ClaimType = ClaimType.MATHEMATICAL) -> Claim:
    return Claim(
        claim_id="c-" + text[:10].replace(" ", "_"),
        text=text,
        type=claim_type,
        submission_provenance=_provenance(),
    )


@pytest.fixture
def make_claim_fx():
    """Fixture wrapper for `make_claim` so tests can import without path hacks."""
    return make_claim


@pytest.fixture
def ctx() -> StubContext:
    return StubContext()


@pytest.fixture
def bb() -> StubBlackboard:
    return StubBlackboard()


@pytest.fixture
def claim_math() -> Claim:
    return make_claim("(a + b)**2 = a**2 + 2*a*b + b**2")


@pytest.fixture
def claim_math_false() -> Claim:
    return make_claim("(a + b)**2 = a**2 + b**2")


@pytest.fixture
def claim_math_ineq() -> Claim:
    return make_claim("x**2 + 1 >= 0", claim_type=ClaimType.MATHEMATICAL)


@pytest.fixture
def claim_math_cv2() -> Claim:
    # Worked-example from §7.2: CV^2 identity.
    return make_claim("CV_squared = Var / mu**2")
