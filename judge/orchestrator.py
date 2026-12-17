"""judge() loop: ingest, decompose, verify, debate, aggregate, emit.

Non-negotiable behaviors enforced here:
  - Every Claim entering the verifier panel MUST carry SubmissionProvenance.
    Unattributed claims raise UnattributedClaimError before any verifier runs.
  - No network at verify time: any verifier declaring `requires_network=True`
    is rejected unless the Context opts in explicitly (`allow_network=True`).
  - Circuit breakers DEGRADE, never fail: a raising verifier is recorded in
    the blackboard's degradation log and the axis reliability prior is lowered;
    the judge still emits.
  - Idempotency: idempotency_key = sha256(artifact_hash + policy_id + calibration_set_id).
    On hit, the prior verdict is returned byte-identically.
  - Per-verdict token cap = 2× profile SLO. On breach → hard stop →
    abstention.reason = BUDGET_EXHAUSTED (emitted as a degenerate verdict).

The orchestrator NEVER authors prose — that is explainer.py's job (another
cluster). The orchestrator only drives the pipeline and calls the emitter.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Protocol

import structlog

from judge.blackboard import Blackboard
from judge.decomposer import DecomposerHint, decompose, prune_redundant
from judge.ingestor import ingest_and_normalize
from judge.memory import VerdictMemory
from judge.providers.base import LLMProvider
from schemas import (
    AbstentionReason,
    AbstentionReport,
    AxisScore,
    Claim,
    ClaimDAG,
    Solution,
    SubmissionProvenance,
    VerifierResult,
    VerifierStatus,
)
from schemas.solution import ArtifactType

if TYPE_CHECKING:  # loose typing — these modules are owned by other clusters
    from judge.verifiers.base import Verifier  # noqa: F401

log = structlog.get_logger(__name__)


# =============================================================================
# Errors
# =============================================================================
class UnattributedClaimError(RuntimeError):
    """A Claim arrived without SubmissionProvenance (trust precondition)."""


class NetworkAtVerifyTimeError(RuntimeError):
    """A verifier declared requires_network=True without explicit opt-in."""


# =============================================================================
# Context / Budget
# =============================================================================
@dataclass
class Budget:
    """Per-verdict budget. The hard cap is 2× profile SLO."""

    token_budget: int = 250_000
    wall_clock_seconds: float | None = None
    tokens_used: int = 0
    started_at: float | None = None  # set on first exhausted() call

    @property
    def hard_token_cap(self) -> int:
        return 2 * self.token_budget

    def add_tokens(self, n: int) -> None:
        self.tokens_used += max(0, int(n))

    def exhausted(self) -> bool:
        # Lazy wall-clock start: first call seeds started_at so the hard
        # token cap is reported even before the first LLM call completes.
        import time as _time  # noqa: PLC0415

        if self.started_at is None:
            self.started_at = _time.monotonic()
        if self.tokens_used >= self.hard_token_cap:
            return True
        if (
            self.wall_clock_seconds is not None
            and _time.monotonic() - self.started_at >= self.wall_clock_seconds
        ):
            return True
        return False


@dataclass
class Policy:
    """Lightweight policy view. The real calibrator/aggregator pulls richer fields."""

    policy_id: str = "default"
    calibration_set_id: str = "unset"
    dispute_band: tuple[float, float] = (0.35, 0.65)
    max_debate_rounds: int = 2
    k_cases: int = 5
    budget_tier: str = "standard"
    novelty_weight: float = 0.1
    allow_network: bool = False
    disclosure_tier: str = "operator"  # submitter | operator | auditor
    max_jurors: int = 11
    k_verifier_fanout: int = 3


@dataclass
class Context:
    """Per-invocation context: `Context(trace_id, budget, policy)`."""

    trace_id: str
    budget: Budget
    policy: Policy
    code_version: str = "0.11.0"
    now: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    adversarial_flag: bool = False

    def allow_network(self) -> bool:
        return bool(self.policy.allow_network)


# =============================================================================
# Convergence & dispute
# =============================================================================
def convergence(blackboard: Blackboard, policy: Policy) -> bool:
    """True when every claim has verifier results outside the dispute band."""
    if not blackboard.claims:
        return True
    for claim in blackboard.claims:
        if not blackboard.verifier_results(claim.claim_id):
            return False
    return not blackboard.disputed_claims(policy.dispute_band)


# =============================================================================
# Idempotency
# =============================================================================
def compute_idempotency_key(
    artifact_hash: str, policy_id: str, calibration_set_id: str
) -> str:
    """Idempotency key over (artifact_hash, policy_id, calibration_set_id)."""
    payload = f"{artifact_hash}|{policy_id}|{calibration_set_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# =============================================================================
# Verifier protocols (loose — other clusters own the concrete ABC)
# =============================================================================
class _VerifierLike(Protocol):
    verifier_id: str
    requires_network: bool

    def run(self, claim: Claim, blackboard: Blackboard, ctx: Context) -> VerifierResult: ...


# =============================================================================
# Pre-flight: provenance + network checks
# =============================================================================
def _check_provenance_everywhere(dag: ClaimDAG) -> None:
    """Each claim must have a SubmissionProvenance object; otherwise abort."""
    for claim in dag.claims:
        if not isinstance(claim.submission_provenance, SubmissionProvenance):
            raise UnattributedClaimError(
                f"Claim {claim.claim_id} has no SubmissionProvenance"
            )
        sp = claim.submission_provenance
        if not sp.submission_id or not sp.tenant_id or not sp.origin_hash:
            raise UnattributedClaimError(
                f"Claim {claim.claim_id} has incomplete SubmissionProvenance"
            )


def _check_no_network_verifiers(
    verifiers: list[_VerifierLike], *, allow_network: bool
) -> None:
    if allow_network:
        return
    offenders = [v.verifier_id for v in verifiers if getattr(v, "requires_network", False)]
    if offenders:
        raise NetworkAtVerifyTimeError(
            f"verifiers {offenders} require network; refusing (v5 §CORE BEHAVIORS)"
        )


# =============================================================================
# Verifier execution (parallel panel + targeted sweep)
# =============================================================================
def _record_verifier_metrics(
    verifier_id: str, profile: str, seconds: float, exc: Exception | None
) -> None:
    """Best-effort Prometheus recording; never fails a verifier run."""
    try:
        from judge.observability.metrics import get_metrics  # noqa: PLC0415

        m = get_metrics()
        m.verifier_latency.labels(verifier_id=verifier_id, profile=profile).observe(seconds)
        m.verifier_invocations.labels(verifier_id=verifier_id, profile=profile).inc()
        if exc is not None:
            m.inc_verifier_error(verifier_id, type(exc).__name__, profile)
    except Exception as err:  # noqa: BLE001
        log.warning("metrics.verifier_record_failed", error=str(err))


def _record_verdict_metrics(verdict: Any, profile: str, seconds: float) -> None:
    """Best-effort Prometheus recording of an emitted verdict."""
    try:
        from judge.observability.metrics import get_metrics  # noqa: PLC0415

        m = get_metrics()
        m.observe_verdict_latency(profile, seconds)
        label = getattr(getattr(verdict, "verdict", None), "label", None)
        label = str(getattr(label, "value", label))
        abstained = bool(getattr(getattr(verdict, "abstention", None), "recommended", False))
        m.inc_verdict_emitted(profile, label, abstained)
        for axis in getattr(verdict, "axes", None) or []:
            m.observe_axis(str(axis.axis), profile, float(axis.score))
        consensus = getattr(getattr(verdict, "jury", None), "actual_consensus", None)
        if consensus is not None:
            m.observe_jury_agreement(profile, float(consensus))
    except Exception as err:  # noqa: BLE001
        log.warning("metrics.verdict_record_failed", error=str(err))


def _run_verifier_safe(
    verifier: _VerifierLike,
    claim: Claim,
    blackboard: Blackboard,
    ctx: Context,
) -> None:
    """Run one verifier; degrade on exception instead of failing."""
    verifier_id = getattr(verifier, "verifier_id", "<unknown>")
    profile = str(getattr(ctx.policy, "policy_id", "default"))
    t0 = time.perf_counter()
    try:
        result = verifier.run(claim, blackboard, ctx)
    except Exception as exc:  # circuit-breaker-equivalent
        _record_verifier_metrics(verifier_id, profile, time.perf_counter() - t0, exc)
        log.warning(
            "verifier.degraded",
            verifier_id=getattr(verifier, "verifier_id", "<unknown>"),
            claim_id=claim.claim_id,
            error=str(exc),
        )
        blackboard.record_degradation(
            verifier_id=getattr(verifier, "verifier_id", "<unknown>"),
            error=str(exc),
            claim_id=claim.claim_id,
            reliability_prior_adjustment=-0.2,
        )
        # Record a neutral-unverifiable result so aggregation has a signal.
        blackboard.add_verifier_result(
            VerifierResult(
                verifier_id=getattr(verifier, "verifier_id", "degraded"),
                verifier_version=getattr(verifier, "verifier_version", "degraded"),
                claim_id=claim.claim_id,
                status=VerifierStatus.UNVERIFIABLE,
                log_likelihood_ratio=0.0,
                elapsed_ms=0,
                reliability_prior=0.0,
                degraded=True,
                error=str(exc),
            )
        )
        return
    _record_verifier_metrics(verifier_id, profile, time.perf_counter() - t0, None)
    blackboard.add_verifier_result(result)
    ctx.budget.add_tokens(result.cost_tokens)


def _fanout(
    claims: list[Claim],
    verifiers: list[_VerifierLike],
    blackboard: Blackboard,
    ctx: Context,
) -> None:
    """Run the full (claim × verifier) cartesian in parallel.

    The verifier panel is embarrassingly parallel per claim
    AND per verifier, because every verifier is idempotent and deposits
    into a thread-safe `Blackboard`. We cap concurrency at
    `JUDGE_VERIFIER_PARALLELISM` (default 16) to stay polite to remote
    providers.
    """
    if not claims or not verifiers:
        return
    import os as _os  # noqa: PLC0415
    import time as _time  # noqa: PLC0415
    from concurrent.futures import (  # noqa: PLC0415
        ThreadPoolExecutor,
        wait,
        FIRST_COMPLETED,
    )

    max_workers_env = _os.environ.get("JUDGE_VERIFIER_PARALLELISM", "16")
    try:
        max_workers = max(1, int(max_workers_env))
    except (TypeError, ValueError):
        max_workers = 16
    total = len(claims) * len(verifiers)
    max_workers = min(max_workers, total)

    # Translate the budget's remaining wall-clock into a deadline for this
    # batch. If the budget has no wall clock, we still cap each wait at
    # 5s so a single stuck provider can't hang the whole panel.
    deadline: float | None = None
    wc = getattr(ctx.budget, "wall_clock_seconds", None)
    started = getattr(ctx.budget, "started_at", None)
    if wc is not None and started is not None:
        deadline = started + wc

    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futs: list = []
        for claim in claims:
            for verifier in verifiers:
                if ctx.budget.exhausted():
                    blackboard.flag("budget_exhausted")
                    break
                futs.append(
                    pool.submit(_run_verifier_safe, verifier, claim, blackboard, ctx)
                )
            if ctx.budget.exhausted():
                break

        pending = set(futs)
        while pending:
            if deadline is not None:
                remaining = deadline - _time.monotonic()
                if remaining <= 0:
                    blackboard.flag("budget_exhausted")
                    break
            else:
                remaining = 5.0
            done, pending = wait(
                pending, timeout=remaining, return_when=FIRST_COMPLETED
            )
            for f in done:
                try:
                    f.result()
                except Exception:  # noqa: BLE001
                    pass
            if ctx.budget.exhausted():
                blackboard.flag("budget_exhausted")
                break
        # Cancel anything still outstanding; best-effort (Python threads
        # can't be interrupted, but future cancellation prevents queued
        # tasks from running).
        for f in pending:
            f.cancel()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def run_parallel_verifiers(
    verifiers: list[_VerifierLike], blackboard: Blackboard, ctx: Context
) -> None:
    """The verifier panel is embarrassingly parallel by claim.

    Claims AND per-claim verifiers run concurrently via a thread pool —
    critical when N-juror `LogicalVerifier` fan-out multiplies every
    claim's work by N. Concurrency capped at
    `JUDGE_VERIFIER_PARALLELISM` (default 16).
    """
    blackboard.record_trace("verifiers.panel.start", n_verifiers=len(verifiers))
    _fanout(list(blackboard.claims), verifiers, blackboard, ctx)
    blackboard.record_trace("verifiers.panel.end")


def run_targeted_verifiers(
    disputed: list[Claim],
    verifiers: list[_VerifierLike],
    blackboard: Blackboard,
    ctx: Context,
) -> None:
    """Only re-run verifiers on still-contested claims."""
    _fanout(disputed, verifiers, blackboard, ctx)


# =============================================================================
# judge()
# =============================================================================
def judge(
    raw_artifact: str,
    *,
    artifact_type: ArtifactType,
    submission_id: str,
    tenant_id: str,
    provider: LLMProvider,
    verifiers: list[_VerifierLike],
    policy: Policy,
    budget: Budget,
    memory: VerdictMemory,
    # Other-cluster collaborators (loose typing — imported lazily).
    build_jury: Callable[..., Any],
    aggregate: Callable[[Blackboard, Policy], list[AxisScore]],
    verdict_head_infer: Callable[..., tuple[Any, AbstentionReport]],
    explain: Callable[..., Any],
    emit: Callable[..., Any],
    run_ddcr: Callable[..., None] | None = None,
    redactor: Any | None = None,
    domain_tags: list[str] | None = None,
    declared_constraints: dict[str, Any] | None = None,
    source_model_stack: list[str] | None = None,
    submission_ts: datetime | None = None,
    adversarial_flag: bool = False,
    code_version: str = "0.11.0",
) -> Any:
    """Execute the judge() loop end-to-end.

    Collaborator callables are injected so this function is testable without
    sibling clusters' concrete implementations present.

    Returns the Verdict produced by the injected `emit()` callable.
    """
    t0 = time.perf_counter()
    ctx = Context(
        trace_id=f"trace_{uuid.uuid4().hex}",
        budget=budget,
        policy=policy,
        code_version=code_version,
        adversarial_flag=adversarial_flag,
    )

    # --- ingest ------------------------------------------------------
    ingest = ingest_and_normalize(
        raw_artifact,
        artifact_type=artifact_type,
        submission_id=submission_id,
        tenant_id=tenant_id,
        domain_tags=domain_tags,
        declared_constraints=declared_constraints,
        source_model_stack=source_model_stack,
        submission_ts=submission_ts,
        policy=policy,
        adversarial_flag=adversarial_flag,
        redactor=redactor,
    )
    solution: Solution = ingest.solution
    submission: SubmissionProvenance = ingest.submission

    # --- idempotency check ------------------------------------------
    idem_key = compute_idempotency_key(
        solution.artifact_hash, policy.policy_id, policy.calibration_set_id
    )
    cached = memory.get_by_idempotency(idem_key)
    if cached is not None:
        log.info("judge.idempotent_hit", idempotency_key=idem_key)
        # Return the cached dict as-is; the caller may rehydrate if needed.
        return cached

    # --- similar-case hints -----------------------------------------
    hints = memory.lookup_similar(solution, k=policy.k_cases)
    assert all(isinstance(h, DecomposerHint) for h in hints)

    # --- decompose + prune ------------------------------------------
    dag = decompose(
        ingest.canonical_text,
        provider=provider,
        submission=submission,
        artifact_type=artifact_type.value,
        domain_tags=solution.domain_tags,
        hints=hints,
    )
    dag = prune_redundant(dag)

    # --- provenance + network preconditions -------------------------
    _check_provenance_everywhere(dag)
    _check_no_network_verifiers(verifiers, allow_network=ctx.allow_network())

    # --- build jury + blackboard ------------------------------------
    blackboard = Blackboard(solution=solution, dag=dag)
    jury = build_jury(ingest.case, policy)
    # Expose the jury on the blackboard so stages like run_ddcr can update
    # it (e.g. to write back actual_consensus after debate). Downstream
    # reads pick up the latest version via `blackboard.jury` instead of
    # the original `jury` local, which would freeze pre-debate state.
    blackboard.jury = jury  # type: ignore[attr-defined]
    blackboard.record_trace("jury.built", n_jurors=getattr(jury, "n_jurors", None))

    # --- budget breach short-circuit --------------------------------
    if ctx.budget.exhausted():
        verdict = _emit_budget_exhausted(
            ingest=ingest,
            dag=dag,
            policy=policy,
            ctx=ctx,
            jury=jury,
            emit=emit,
        )
        _record_verdict_metrics(verdict, policy.policy_id, time.perf_counter() - t0)
        return verdict

    # --- verifier panel ---------------------------------------------
    run_parallel_verifiers(verifiers, blackboard, ctx)

    # --- debate on disputed claims ----------------------------------
    rounds = 0
    while not convergence(blackboard, policy):
        if ctx.budget.exhausted():
            blackboard.flag("budget_exhausted")
            break
        if rounds >= policy.max_debate_rounds:
            break
        disputed = blackboard.disputed_claims(policy.dispute_band)
        if not disputed:
            break
        if run_ddcr is not None:
            try:
                run_ddcr(disputed, blackboard, ctx)
            except Exception as exc:
                log.warning("debate.degraded", error=str(exc))
                blackboard.record_degradation(
                    verifier_id="debate",
                    error=str(exc),
                    reliability_prior_adjustment=-0.1,
                )
        run_targeted_verifiers(disputed, verifiers, blackboard, ctx)
        rounds += 1

    # Re-read jury from the blackboard: run_ddcr may have updated it with
    # actual_consensus / diversity_score after debate.
    jury = getattr(blackboard, "jury", jury)

    # --- aggregate + verdict head -----------------------------------
    axis_scores = aggregate(blackboard, policy)
    verdict_core, abstention = verdict_head_infer(
        axis_scores,
        {
            "degradations": blackboard.degradations,
            "flags": blackboard.flags,
            "budget_exhausted": ctx.budget.exhausted(),
            "policy": policy,
            "jury": jury,
        },
    )

    # --- explain + emit ---------------------------------------------
    report = explain(solution, blackboard, axis_scores, verdict_core, abstention, policy)
    verdict = emit(
        ingest=ingest,
        dag=dag,
        blackboard=blackboard,
        axis_scores=axis_scores,
        verdict_core=verdict_core,
        abstention=abstention,
        rationale=report,
        jury=jury,
        ctx=ctx,
        idempotency_key=idem_key,
    )

    memory.store(solution, verdict, idem_key, claim_count=len(dag.claims))
    _record_verdict_metrics(verdict, policy.policy_id, time.perf_counter() - t0)
    return verdict


def _emit_budget_exhausted(
    *,
    ingest,
    dag: ClaimDAG,
    policy: Policy,
    ctx: Context,
    jury,
    emit: Callable[..., Any],
) -> Any:
    """Emit a minimal verdict flagging BUDGET_EXHAUSTED.

    The emitter is still responsible for hashing/signing/disclosure; the
    orchestrator here only hands it the degenerate state.
    """
    abstention = AbstentionReport(
        recommended=True,
        reason=AbstentionReason.BUDGET_EXHAUSTED,
        rendered=None,
        context={"tokens_used": ctx.budget.tokens_used, "hard_cap": ctx.budget.hard_token_cap},
    )
    bb = Blackboard(solution=ingest.solution, dag=dag)
    bb.flag("budget_exhausted")
    return emit(
        ingest=ingest,
        dag=dag,
        blackboard=bb,
        axis_scores=[],
        verdict_core=None,
        abstention=abstention,
        rationale=None,
        jury=jury,
        ctx=ctx,
        idempotency_key=compute_idempotency_key(
            ingest.solution.artifact_hash, policy.policy_id, policy.calibration_set_id
        ),
    )
