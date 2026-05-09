"""Verifier panel (v5).

Each verifier is a narrowly scoped check returning a `VerifierResult`.
The base class `Verifier` wraps every `run()` with a circuit breaker and
degrade-never-fail exception handling (design §4.5).
"""
from judge.verifiers.base import (
    CircuitBreaker,
    CircuitBreakerOpen,
    Verifier,
    VerifierConfig,
    VerifierError,
    clip_log_lr,
    degraded_result,
)
from judge.verifiers.formal_smt import FormalSMTVerifier
from judge.verifiers.logical import LogicalVerifier
from judge.verifiers.math_cas import MathCASVerifier
from judge.verifiers.novelty import NoveltyVerifier
from judge.verifiers.retrieval import (
    NetworkForbiddenError,
    RetrievalDoc,
    RetrievalIndexMismatch,
    RetrievalSnapshot,
    RetrievalVerifier,
)
from judge.verifiers.sandbox import (
    FirecrackerSandbox,
    GVisorSandbox,
    LocalSubprocessSandbox,
    SandboxRefused,
    SandboxResult,
    SandboxRunner,
    SandboxVerifier,
)
from judge.verifiers.simulator import SimulatorVerifier

__all__ = [
    "CircuitBreaker",
    "CircuitBreakerOpen",
    "FirecrackerSandbox",
    "FormalSMTVerifier",
    "GVisorSandbox",
    "LocalSubprocessSandbox",
    "LogicalVerifier",
    "MathCASVerifier",
    "NetworkForbiddenError",
    "NoveltyVerifier",
    "RetrievalDoc",
    "RetrievalIndexMismatch",
    "RetrievalSnapshot",
    "RetrievalVerifier",
    "SandboxRefused",
    "SandboxResult",
    "SandboxRunner",
    "SandboxVerifier",
    "SimulatorVerifier",
    "Verifier",
    "VerifierConfig",
    "VerifierError",
    "clip_log_lr",
    "degraded_result",
]
