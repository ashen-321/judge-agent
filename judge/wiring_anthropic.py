"""Production wiring (v0) — Anthropic via Bedrock + LogicalVerifier.

Configuration is read from environment variables, with optional support for
a repo-local `.env` file (loaded at factory time when `python-dotenv` is
installed). Real OS env vars always win over `.env`. Override the .env path
with `JUDGE_ENV_FILE`.

Required (or the server falls back to the offline stub):
  JUDGE_MCP_PROVIDER_MODEL_ID   Bedrock model id your account can invoke.
                                Model ids rotate — we intentionally do not
                                bake a default. Discover via
                                `aws bedrock list-foundation-models
                                --region <r> --by-provider anthropic` or
                                the AWS Bedrock console.
  JUDGE_MCP_PROVIDER_REGION     AWS region (falls back to AWS_REGION).

Optional:
  JUDGE_MCP_WIRE_PY=judge.wiring_anthropic:make_judge_runner
  JUDGE_CALIBRATION_ID=default-v0
  JUDGE_CALIBRATION_ROOT=./calibration
  JUDGE_MCP_SKIP_PROVIDER_PROBE=1   Bypass the startup Converse probe.
  JUDGE_ENV_FILE=./.env              Path to the .env file.
  JUDGE_WALL_CLOCK_SECONDS=120       Inner-pipeline wall-clock cap per
                                     verdict. Once exceeded, run stops
                                     gracefully and emits
                                     `budget_exhausted` with flags.
  JUDGE_HARD_TIMEOUT_SLACK_S=10      Extra seconds added on top of
                                     JUDGE_WALL_CLOCK_SECONDS before the
                                     MCP-boundary future is cancelled and
                                     a synthetic abstention returned. The
                                     effective client-visible cap is
                                     JUDGE_WALL_CLOCK_SECONDS + this. Keep
                                     the sum <= the MCP client's request
                                     timeout.

Multi-juror mode (default on):
  JUDGE_JURY_SIZE=5                  Desired jurors (1..11). Final count
                                     respects profile cap + odd-parity +
                                     live-provider count.
  JUDGE_JURY_SEED=0                  Deterministic temperature schedule.
  JUDGE_JURY_INTENSITY_FLOOR=auto    `auto` respects profile ceiling;
                                     `single_pass` disables debate.
  JUDGE_JURY_POOL=""                 Comma-separated provider ids the jury
                                     may draw from (e.g.
                                     `mantle-qwen3-coder,claude-opus-latest`).
                                     Empty = use every live provider.
                                     Duplicates (same `model_id`) are auto-
                                     dropped to avoid sibling jurors.
  BEDROCK_MANTLE_URL / AWS_BEARER_TOKEN_BEDROCK  Enable Mantle providers.

When `JUDGE_JURY_SIZE >= 3` and fewer than 2 live providers can be
built (e.g. no Mantle creds), the factory refuses to start — set
`JUDGE_JURY_SIZE=1` to opt back into single-juror mode.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Callable

import yaml

from judge import emitter as _emitter
from judge.calibration.loader import (
    CalibrationBundleError,
    LoadedBundle,
    load_bundle,
)
from judge.debate import DebateParticipants, run_debate
from judge.jury import build_jury as _core_build_jury
from judge.jury import load_provider_registry
from judge.memory import VerdictMemory
from judge.orchestrator import Budget, Policy, judge
from judge.provider_factory import build_live_providers
from judge.providers.base import LLMProvider
from judge.verifiers.base import VerifierConfig
from judge.verifiers.logical import LogicalVerifier
from judge.wiring import (
    _OfflineStubProvider,
    _PROFILES_DIR,
    _VALID_PROFILES,
    _artifact_type,
    _stub_build_jury,
)
from schemas import (
    AbstentionReason,
    AbstentionReport,
    AxisScore,
)
from schemas.verdict import VerdictCore, VerdictLabel

log = logging.getLogger("judge.wiring_anthropic")

WIRING_STATUS = "anthropic_v0"
_LOGICAL_RELIABILITY_PRIOR = 0.70


# =============================================================================
# Optional .env loader — best-effort, no-op if python-dotenv is missing.
# Lets users drop settings into a repo-local .env instead of sourcing a shell.
# =============================================================================
def _load_dotenv_if_present() -> None:
    path = Path(os.environ.get("JUDGE_ENV_FILE", ".env"))
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv  # noqa: PLC0415
    except ImportError:
        log.debug(
            "wiring_anthropic.dotenv_skip path=%s reason=python-dotenv_not_installed",
            path,
        )
        return
    # `override=False` — real env vars still win over .env.
    load_dotenv(path, override=False)
    log.info("wiring_anthropic.dotenv_loaded path=%s", path)


# =============================================================================
# Provider resolution — model id / region / auth are read from env (or .env).
# No hardcoded defaults: Bedrock model ids rotate, and baking one into source
# just creates silent drift. If `JUDGE_MCP_PROVIDER_MODEL_ID` is unset, the
# server falls back to the offline stub with a clear log line.
# =============================================================================
def _probe_provider(provider: "LLMProvider") -> tuple[bool, str | None]:
    """Send a tiny Converse to confirm the model id + creds actually work.

    Bedrock's `health_check` only confirms boto3 is importable — it does not
    validate that the caller's account has access to the configured model or
    inference profile. A one-token probe here surfaces that at startup rather
    than on every verifier call.
    """
    from judge.providers.base import Message  # noqa: PLC0415

    try:
        # Intentionally omit `temperature` — some newer Anthropic models on
        # Bedrock (e.g. claude-opus-4-7) reject temperature as deprecated.
        provider.complete(
            [Message(role="user", content="hi")],
            max_tokens=1,
        )
        return True, None
    except Exception as exc:  # noqa: BLE001 — we want any failure to fall back
        return False, str(exc)


def _make_provider() -> LLMProvider:
    model_id = os.environ.get("JUDGE_MCP_PROVIDER_MODEL_ID")
    region = os.environ.get(
        "JUDGE_MCP_PROVIDER_REGION", os.environ.get("AWS_REGION")
    )
    if not model_id:
        log.warning(
            "wiring_anthropic.model_id_unset — set JUDGE_MCP_PROVIDER_MODEL_ID "
            "(e.g. in .env) to a Bedrock model id your account can invoke. "
            "Falling back to offline stub."
        )
        return _OfflineStubProvider()
    if not region:
        log.warning(
            "wiring_anthropic.region_unset — set JUDGE_MCP_PROVIDER_REGION or "
            "AWS_REGION. Falling back to offline stub."
        )
        return _OfflineStubProvider()
    skip_probe = os.environ.get("JUDGE_MCP_SKIP_PROVIDER_PROBE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    try:
        from judge.providers.bedrock_runtime import BedrockRuntimeProvider

        provider = BedrockRuntimeProvider(
            provider_id="bedrock-anthropic",
            model_id=model_id,
            family="anthropic",
            capabilities=("json_mode", "long_context"),
            region=region,
        )
    except Exception as exc:
        log.warning(
            "wiring_anthropic.provider_fallback reason=%s — using offline stub",
            exc,
        )
        return _OfflineStubProvider()

    if skip_probe:
        log.info(
            "wiring_anthropic.provider bedrock model=%s region=%s probe=skipped",
            model_id,
            region,
        )
        return provider

    ok, err = _probe_provider(provider)
    if ok:
        log.info(
            "wiring_anthropic.provider bedrock model=%s region=%s probe=ok",
            model_id,
            region,
        )
        return provider

    log.error(
        "wiring_anthropic.provider_probe_failed model=%s region=%s err=%s",
        model_id,
        region,
        err,
    )
    log.error(
        "wiring_anthropic.provider_fallback — falling back to offline stub. "
        "Fix: set JUDGE_MCP_PROVIDER_MODEL_ID (in .env) to a Bedrock model id "
        "your account can invoke in JUDGE_MCP_PROVIDER_REGION. Discover ids "
        "via `aws bedrock list-foundation-models --region <r> --by-provider "
        "anthropic` or the AWS Bedrock console. Skip this probe with "
        "JUDGE_MCP_SKIP_PROVIDER_PROBE=1."
    )
    return _OfflineStubProvider()


# =============================================================================
# Profile → Policy (reuses format from judge/wiring.py but keyed to this module)
# =============================================================================
def _load_profile(name: str) -> dict[str, Any]:
    if name not in _VALID_PROFILES:
        raise ValueError(f"unknown profile {name!r}; valid: {sorted(_VALID_PROFILES)}")
    path = _PROFILES_DIR / f"{name}.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _policy_from_profile(profile_name: str, bundle: LoadedBundle | None) -> Policy:
    cfg = _load_profile(profile_name)
    dispute = cfg.get("dispute_band") or {}
    lo = float(dispute.get("lower", 0.35))
    hi = float(dispute.get("upper", 0.65))
    jury_cfg = cfg.get("jury") or {}
    return Policy(
        policy_id=profile_name,
        calibration_set_id=bundle.calibration_set_id if bundle else "missing",
        dispute_band=(lo, hi),
        max_debate_rounds=int(cfg.get("max_debate_rounds", 2)),
        k_cases=int(cfg.get("k_cases", 5)),
        budget_tier=str(jury_cfg.get("budget_tier", cfg.get("budget_tier", "standard"))),
        novelty_weight=float(cfg.get("novelty_weight", 0.1)),
        allow_network=False,
        disclosure_tier=str(cfg.get("disclosure_tier", "operator")),
        max_jurors=int(jury_cfg.get("n_jurors_cap", 11)),
        k_verifier_fanout=int(jury_cfg.get("k_verifier_fanout", 3)),
    )


# =============================================================================
# aggregate — real (logical axis only; empty for others in v0)
# =============================================================================
def _sigmoid(x: float) -> float:
    # Avoid overflow.
    if x > 50:
        return 1.0
    if x < -50:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _make_aggregate() -> Callable[[Any, Policy], list[AxisScore]]:
    def aggregate(blackboard: Any, policy: Policy) -> list[AxisScore]:
        # Group verifier results by claim axis. In v0 only logical-type
        # claims are verified, so we produce at most one AxisScore.
        claim_type_by_id: dict[str, str] = {}
        for claim in blackboard.claims:
            claim_type_by_id[claim.claim_id] = getattr(claim.type, "value", str(claim.type))

        # axis label → list of (log_lr, reliability_prior, verifier_id, status)
        buckets: dict[str, list[tuple[float, float, str, str]]] = {}
        for r in blackboard.all_results():
            if r.degraded or r.log_likelihood_ratio is None:
                continue
            claim_type = claim_type_by_id.get(r.claim_id, "logical")
            # ClaimType.LOGICAL → axis "logical"; MATHEMATICAL → "math"; others
            # fall through to "logical" in v0 since we only run LogicalVerifier.
            axis = "math" if claim_type == "mathematical" else "logical"
            buckets.setdefault(axis, []).append(
                (
                    float(r.log_likelihood_ratio),
                    float(r.reliability_prior),
                    r.verifier_id,
                    str(getattr(r.status, "value", r.status)),
                )
            )

        out: list[AxisScore] = []
        for axis, rows in buckets.items():
            total_llr = sum(row[0] for row in rows)
            score = _sigmoid(total_llr)
            avg_prior = sum(row[1] for row in rows) / len(rows)
            out.append(
                AxisScore(
                    axis=axis,  # type: ignore[arg-type]
                    score=score,
                    uncertainty=max(0.0, min(1.0, 1.0 - avg_prior)),
                    reliability_prior=avg_prior,
                    interval=None,
                    components=[
                        {
                            "verifier_id": vid,
                            "status": status,
                            "log_lr": llr,
                            "reliability_prior": prior,
                        }
                        for (llr, prior, vid, status) in rows
                    ],
                )
            )
        return out

    return aggregate


# =============================================================================
# verdict_head_infer — real, bundle-driven, heuristic v0
# =============================================================================
def _uniform_probs() -> dict[VerdictLabel, float]:
    return {label: 0.25 for label in VerdictLabel}


def _label_from_score(s: float, tau_reject: float, tau_accept: float) -> VerdictLabel:
    if s < tau_reject:
        return VerdictLabel.LIKELY_FLAWED
    if s >= tau_accept:
        return VerdictLabel.TRUSTWORTHY
    # Middle band: if closer to accept, conditional; closer to reject, unverified.
    midpoint = 0.5 * (tau_reject + tau_accept)
    return (
        VerdictLabel.CONDITIONALLY_TRUSTWORTHY if s >= midpoint else VerdictLabel.UNVERIFIED
    )


def _heuristic_probs(s: float) -> dict[VerdictLabel, float]:
    # Soft triangular bump over the four ordinal labels at anchors 0.15/0.4/0.6/0.85.
    anchors = {
        VerdictLabel.LIKELY_FLAWED: 0.15,
        VerdictLabel.UNVERIFIED: 0.40,
        VerdictLabel.CONDITIONALLY_TRUSTWORTHY: 0.60,
        VerdictLabel.TRUSTWORTHY: 0.85,
    }
    # Inverse-distance weighting with temperature.
    tau = 0.12
    weights = {lbl: math.exp(-((s - a) ** 2) / (2 * tau * tau)) for lbl, a in anchors.items()}
    total = sum(weights.values()) or 1.0
    return {lbl: w / total for lbl, w in weights.items()}


def _make_verdict_head(
    bundle: LoadedBundle | None,
) -> Callable[[list[AxisScore], dict], tuple[VerdictCore | None, AbstentionReport]]:
    def infer(
        axis_scores: list[AxisScore], meta: dict
    ) -> tuple[VerdictCore | None, AbstentionReport]:
        if bundle is None:
            return None, AbstentionReport(
                recommended=True,
                reason=AbstentionReason.CALIBRATION_MISSING,
                context={"wiring": WIRING_STATUS, "reason_detail": "no calibration bundle loaded"},
            )
        if not axis_scores:
            return None, AbstentionReport(
                recommended=True,
                reason=AbstentionReason.LOW_EFFECTIVE_CHANNELS,
                context={
                    "wiring": WIRING_STATUS,
                    "calibration_id": bundle.calibration_set_id,
                    "reason_detail": "no verifier produced a usable axis score",
                },
            )

        # Weighted mean of axis scores by reliability prior.
        num = sum(a.score * a.reliability_prior for a in axis_scores)
        den = sum(a.reliability_prior for a in axis_scores) or 1.0
        s = max(0.0, min(1.0, num / den))

        tau_r = float(bundle.thresholds.get("tau_reject", 0.35))
        tau_a = float(bundle.thresholds.get("tau_accept", 0.65))
        label = _label_from_score(s, tau_r, tau_a)
        probs = _heuristic_probs(s)

        core = VerdictCore(
            label=label,
            label_probabilities=probs,
            point_estimate_S=s,
            S_lambda=s,
            interval_S={"lower": max(0.0, s - 0.1), "upper": min(1.0, s + 0.1), "method": "heuristic_v0"},
            prediction_set_label={"set": [label.value], "method": "argmax_v0"},
            agreement_invariant={"method": "not_computed_v0"},
        )
        return core, AbstentionReport(recommended=False, reason=None, context={"wiring": WIRING_STATUS})

    return infer


# =============================================================================
# explain — minimal prose from axis components
# =============================================================================
def _make_explain() -> Callable[..., str | None]:
    def explain(solution, blackboard, axis_scores, verdict_core, abstention, policy) -> str | None:
        n_results = len(blackboard.all_results())
        if not axis_scores:
            return None
        parts = [f"Based on {n_results} verifier pass(es):"]
        for a in axis_scores:
            parts.append(
                f"  - axis={a.axis} score={a.score:.2f} "
                f"uncertainty={a.uncertainty:.2f} components={len(a.components)}"
            )
        return "\n".join(parts)

    return explain


# =============================================================================
# Jury / debate / verifier plumbing
# =============================================================================
def _desired_jury_size() -> int:
    raw = os.environ.get("JUDGE_JURY_SIZE", "5")
    try:
        n = int(raw)
    except (TypeError, ValueError):
        log.warning("wiring_anthropic.bad_jury_size value=%r — defaulting to 5", raw)
        return 5
    return max(1, min(n, 11))


def _jury_seed() -> int:
    try:
        return int(os.environ.get("JUDGE_JURY_SEED", "0"))
    except (TypeError, ValueError):
        return 0


def _build_live_provider_pool(
    default_provider: LLMProvider,
) -> tuple[dict[str, LLMProvider], list[dict[str, Any]]]:
    """Return `(live_providers, filtered_registry)`.

    `filtered_registry` keeps only entries we managed to instantiate, plus a
    synthetic entry for the default provider if it isn't already in the
    registry — so `build_jury` can always pick it.
    """
    try:
        registry = load_provider_registry()
    except Exception as exc:  # noqa: BLE001
        log.warning("wiring_anthropic.registry_load_failed err=%s", exc)
        registry = []

    live = build_live_providers(registry)

    # Ensure the default provider is represented in the live pool so the
    # jury can always include it, even if providers.yaml doesn't list it.
    default_id = default_provider.provider_id
    if default_id not in live and not isinstance(default_provider, _OfflineStubProvider):
        live[default_id] = default_provider
        registry = list(registry) + [
            {
                "id": default_id,
                "provider": "bedrock_runtime",
                "model_id": default_provider.model_id,
                "family": "anthropic",
                "capability_rank": 1,
            }
        ]

    # Optional operator-supplied allowlist of provider ids to use for jury
    # selection. Empty / unset → use every live provider.
    pool_env = os.environ.get("JUDGE_JURY_POOL", "").strip()
    if pool_env:
        allowed = {p.strip() for p in pool_env.split(",") if p.strip()}
        missing = allowed - set(live.keys())
        if missing:
            log.warning(
                "wiring_anthropic.jury_pool_missing_ids ids=%s — "
                "they were not in the live provider set; ignoring",
                sorted(missing),
            )
        live = {pid: prov for pid, prov in live.items() if pid in allowed}

    # De-duplicate by model_id: two registry entries that resolve to the same
    # underlying model (e.g. a `us.`-prefixed cross-region profile and a
    # plain `anthropic.*` on-demand id) must not count as two jurors. Keep
    # the first occurrence, log the dropped ones.
    seen_models: dict[str, str] = {}
    deduped: dict[str, LLMProvider] = {}
    for pid, prov in live.items():
        model = getattr(prov, "model_id", pid)
        if model in seen_models:
            log.info(
                "wiring_anthropic.jury_pool_dedup kept=%s dropped=%s model_id=%s",
                seen_models[model],
                pid,
                model,
            )
            continue
        seen_models[model] = pid
        deduped[pid] = prov
    live = deduped

    filtered = [e for e in registry if str(e.get("id")) in live]
    return live, filtered


def _build_real_jury(
    live_providers: dict[str, LLMProvider],
    filtered_registry: list[dict[str, Any]],
    jury_ref: list[Any],
) -> Callable[..., Any]:
    """Wrap `judge.jury.build_jury` with our env-driven size + pool.

    `jury_ref` is a single-element list we mutate so the `run_ddcr` and
    `verdict_head_infer` closures can see the same live Jury object.
    """
    desired = _desired_jury_size()
    seed = _jury_seed()
    intensity_floor = os.environ.get("JUDGE_JURY_INTENSITY_FLOOR", "auto").lower()

    def build(case: Any, policy: Policy) -> Any:
        # We cap by min(desired, policy.max_jurors, len(pool)). build_jury
        # reads policy.max_jurors so we set it on a shallow-copied Policy.
        effective_cap = min(desired, policy.max_jurors, len(live_providers) or 1)
        if effective_cap < 1:
            effective_cap = 1
        capped_policy = Policy(
            **{**policy.__dict__, "max_jurors": effective_cap}
        )
        if filtered_registry:
            jury = _core_build_jury(
                case, capped_policy, registry=filtered_registry, seed=seed
            )
        else:
            # No registry at all → single-juror stub (should only happen in
            # offline-stub mode).
            jury = _stub_build_jury(case, capped_policy)

        if intensity_floor == "single_pass" and jury.intensity != "single_pass":
            jury = jury.model_copy(update={"intensity": "single_pass"})

        jury_ref[0] = jury
        log.info(
            "wiring_anthropic.jury_built n=%d intensity=%s models=%s families=%s",
            jury.n_jurors,
            jury.intensity,
            jury.model_ids,
            dict(jury.model_family_counts),
        )
        return jury

    return build


def _make_run_ddcr(
    live_providers: dict[str, LLMProvider],
    jury_ref: list[Any],
) -> Callable[..., None]:
    """Return a `run_ddcr(disputed, blackboard, ctx)` callable.

    Picks adversary_a / adversary_b / judge from the current jury's
    `model_ids`, forwards to `judge.debate.run_debate`, deposits results on
    the blackboard, then updates `jury.actual_consensus` in place
    (via model_copy, re-stored into `jury_ref`).
    """

    def run_ddcr(disputed: list[Any], blackboard: Any, ctx: Any) -> None:
        jury = jury_ref[0]
        if jury is None:
            log.warning("wiring_anthropic.run_ddcr.no_jury — skipping debate")
            return
        model_ids = list(jury.model_ids)
        # Resolve roles — need 2 distinct providers minimum.
        resolvable = [mid for mid in model_ids if mid in live_providers]
        if len(resolvable) < 2:
            log.info(
                "wiring_anthropic.run_ddcr.skip reason=insufficient_providers "
                "resolvable=%d",
                len(resolvable),
            )
            return
        a = live_providers[resolvable[0]]
        b = live_providers[resolvable[1 if len(resolvable) > 1 else 0]]
        j = live_providers[resolvable[-1]]
        participants = DebateParticipants(adversary_a=a, adversary_b=b, judge=j)

        try:
            results = run_debate(
                disputed, blackboard, ctx, jury=jury, participants=participants
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("wiring_anthropic.run_ddcr.exception err=%s", exc)
            return

        support_probs: list[float] = []
        for r in results:
            blackboard.add_verifier_result(r)
            # DebateTranscript → VerifierResult mapping: log_lr already
            # encodes support probability. Recover p from log_lr for
            # consensus averaging.
            if r.log_likelihood_ratio is not None and not r.degraded:
                lr = r.log_likelihood_ratio
                # Inverse of the logit transform used in _transcript_to_result.
                p = 1.0 / (1.0 + math.exp(-lr))
                support_probs.append(p)

        if support_probs:
            consensus = sum(support_probs) / len(support_probs)
            jury_ref[0] = jury.model_copy(
                update={"actual_consensus": round(consensus, 4)}
            )
            log.info(
                "wiring_anthropic.run_ddcr.consensus value=%.3f "
                "over_claims=%d threshold=%.2f",
                consensus,
                len(support_probs),
                jury.consensus_threshold,
            )

    return run_ddcr


def _build_verifiers_for_jury(
    default_provider: LLMProvider,
    live_providers: dict[str, LLMProvider],
    jury_model_ids: list[str],
    k_fanout: int,
) -> list[LogicalVerifier]:
    """One `LogicalVerifier` per juror, capped at `k_fanout`.

    Each verifier gets a distinct `verifier_id` so blackboard buckets don't
    collide and the aggregator treats them as independent evidence channels.
    """
    fanout = max(1, min(k_fanout, len(jury_model_ids)))
    selected_ids: list[str] = []
    for mid in jury_model_ids[:fanout]:
        if mid in live_providers:
            selected_ids.append(mid)
    if not selected_ids:
        # Degenerate: no matches. Use the default provider alone.
        return [LogicalVerifier(default_provider)]

    verifiers: list[LogicalVerifier] = []
    for idx, mid in enumerate(selected_ids):
        provider = live_providers[mid]
        verifier = LogicalVerifier(
            provider,
            config=VerifierConfig(
                verifier_id=f"logical-{idx}",
                verifier_version="probe-v1",
                reliability_prior_seed=0.70,
                timeout_s=float(
                    os.environ.get("JUDGE_VERIFIER_TIMEOUT_S", "20")
                ),
            ),
        )
        verifiers.append(verifier)
    return verifiers


# =============================================================================
# Public factory
# =============================================================================
def make_judge_runner() -> Callable[[dict[str, Any]], dict[str, Any]]:
    _load_dotenv_if_present()
    provider = _make_provider()
    memory = VerdictMemory(
        path=Path(os.environ.get("JUDGE_MEMORY_PATH", "./.state/verdicts.jsonl"))
    )

    # Load calibration bundle (optional).
    bundle_id = os.environ.get("JUDGE_CALIBRATION_ID")
    bundle_root = Path(os.environ.get("JUDGE_CALIBRATION_ROOT", "./calibration"))
    try:
        bundle = load_bundle(bundle_id, root=bundle_root)
    except CalibrationBundleError as exc:
        log.error("wiring_anthropic.bundle_invalid id=%s err=%s", bundle_id, exc)
        bundle = None
    if bundle is None:
        log.warning(
            "wiring_anthropic.no_bundle id=%s root=%s — verdicts will abstain with calibration_missing",
            bundle_id,
            bundle_root,
        )
    else:
        if not bundle.signed:
            log.warning(
                "wiring_anthropic.bundle_unsigned id=%s — do not use for production judgments",
                bundle.calibration_set_id,
            )
        log.info("wiring_anthropic.bundle_loaded id=%s", bundle.calibration_set_id)

    # Build the live provider pool (includes the default provider).
    live_providers, filtered_registry = _build_live_provider_pool(provider)

    desired_size = _desired_jury_size()
    if desired_size >= 3 and len(live_providers) < 2:
        msg = (
            "wiring_anthropic.insufficient_providers desired_jury_size=%d "
            "live_providers=%d — refusing to start multi-juror mode. "
            "Either (a) add credentials so more providers can be built "
            "(BEDROCK_MANTLE_URL + AWS_BEARER_TOKEN_BEDROCK for Mantle "
            "families; JUDGE_MCP_PROVIDER_MODEL_ID + creds for Bedrock "
            "Anthropic), or (b) set JUDGE_JURY_SIZE=1 to opt into "
            "single-juror mode explicitly."
        ) % (desired_size, len(live_providers))
        log.error(msg)
        raise RuntimeError(msg)

    aggregate = _make_aggregate()
    verdict_head_infer = _make_verdict_head(bundle)
    explain = _make_explain()

    # Jury state is shared between build_jury and run_ddcr via a single-
    # element list so debate can update actual_consensus in place.
    jury_ref: list[Any] = [None]
    build_jury = _build_real_jury(live_providers, filtered_registry, jury_ref)
    run_ddcr = _make_run_ddcr(live_providers, jury_ref)

    # Capture for describe_wiring.
    _state["bundle"] = bundle
    _state["provider_id"] = provider.provider_id
    _state["live_provider_ids"] = sorted(live_providers.keys())
    _state["jury_ref"] = jury_ref
    _state["desired_jury_size"] = desired_size

    def run(request: dict[str, Any]) -> dict[str, Any]:
        artifact = request.get("artifact")
        if not artifact or not isinstance(artifact, str):
            raise ValueError("'artifact' must be a non-empty string")

        profile_name = str(request.get("profile") or "standard_research")
        policy = _policy_from_profile(profile_name, bundle)
        wall_clock_env = os.environ.get("JUDGE_WALL_CLOCK_SECONDS", "120")
        try:
            wall_clock = float(wall_clock_env)
        except (TypeError, ValueError):
            wall_clock = 120.0
        budget = Budget(
            token_budget=250_000,
            wall_clock_seconds=wall_clock,
        )

        # Build a jury first so we can size the verifier fan-out correctly.
        # We pre-build via a fake case… no: build_jury is called by judge()
        # with the real case. To fan out verifiers we need jury.model_ids
        # upfront, so we keep the single-provider verifier for the initial
        # pass and let debate pick up slack for multi-juror runs. (Verifier
        # fan-out is applied at make_judge_runner time below for the top-k
        # providers from the registry, which is a reasonable superset of
        # any jury roster.)
        verifiers = _build_verifiers_for_jury(
            default_provider=provider,
            live_providers=live_providers,
            jury_model_ids=sorted(live_providers.keys())[: policy.k_verifier_fanout],
            k_fanout=policy.k_verifier_fanout if desired_size >= 3 else 1,
        )

        # Hard wall-clock cap at the MCP boundary. Even if the inner
        # pipeline has a budget, a single stuck provider can still hang
        # the main thread. This ensures the MCP client always sees a
        # response before its own request timeout.
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FTimeout  # noqa: PLC0415

        def _run_judge() -> Any:
            return judge(
                raw_artifact=artifact,
                artifact_type=_artifact_type(request.get("artifact_type")),
                submission_id=str(request.get("submission_id") or f"sub_{os.urandom(4).hex()}"),
                tenant_id=str(request.get("tenant_id") or "default"),
                provider=provider,
                verifiers=verifiers,
                policy=policy,
                budget=budget,
                memory=memory,
                build_jury=build_jury,
                aggregate=aggregate,
                verdict_head_infer=verdict_head_infer,
                explain=explain,
                emit=_emitter.emit,
                run_ddcr=run_ddcr,
                adversarial_flag=bool(request.get("adversarial_flag", False)),
            )

        # Give the inner pipeline a small slack above its own budget so it
        # has time to emit a budget_exhausted verdict cleanly. Configurable
        # via JUDGE_HARD_TIMEOUT_SLACK_S (default 10s).
        slack_env = os.environ.get("JUDGE_HARD_TIMEOUT_SLACK_S", "10")
        try:
            slack = float(slack_env)
        except (TypeError, ValueError):
            slack = 10.0
        hard_deadline = wall_clock + slack
        executor = ThreadPoolExecutor(max_workers=1)
        fut = executor.submit(_run_judge)
        try:
            verdict = fut.result(timeout=hard_deadline)
        except _FTimeout:
            fut.cancel()
            log.error(
                "wiring_anthropic.hard_timeout seconds=%.1f — returning "
                "synthetic budget_exhausted abstention",
                hard_deadline,
            )
            executor.shutdown(wait=False, cancel_futures=True)
            return {
                "wiring_status": WIRING_STATUS,
                "abstention": {
                    "recommended": True,
                    "reason": "budget_exhausted",
                    "context": {
                        "wiring": WIRING_STATUS,
                        "reason_detail": (
                            f"hard wall-clock timeout after {hard_deadline:.0f}s "
                            f"(JUDGE_WALL_CLOCK_SECONDS={wall_clock:.0f}s + "
                            f"JUDGE_HARD_TIMEOUT_SLACK_S={slack:.0f}s)"
                        ),
                    },
                },
                "verdict": None,
                "axes": [],
            }
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        if isinstance(verdict, dict):
            return verdict
        return verdict.model_dump(mode="json")

    return run


_state: dict[str, Any] = {
    "bundle": None,
    "provider_id": None,
    "live_provider_ids": [],
    "jury_ref": None,
    "desired_jury_size": None,
}


def describe_wiring() -> dict[str, Any]:
    bundle: LoadedBundle | None = _state.get("bundle")
    jury_ref = _state.get("jury_ref") or [None]
    current_jury = jury_ref[0] if jury_ref else None
    desired = _state.get("desired_jury_size")
    live_ids = _state.get("live_provider_ids") or []
    debate_enabled = bool(desired and desired >= 2 and len(live_ids) >= 2)
    info: dict[str, Any] = {
        "wiring": WIRING_STATUS,
        "calibration_id": bundle.calibration_set_id if bundle else None,
        "verifiers": ["logical"],
        "provider": _state.get("provider_id"),
        "live_provider_ids": list(live_ids),
        "desired_jury_size": desired,
        "debate_enabled": debate_enabled,
        "note": (
            "anthropic_v0 wiring: Bedrock Anthropic + optional Mantle providers, "
            "LogicalVerifier fan-out, multi-juror debate, heuristic label head "
            "(not a trained ordinal head). Real ordinal head + conformal CP are "
            "follow-ups."
        ),
    }
    if current_jury is not None:
        info["jury_size"] = current_jury.n_jurors
        info["jury_intensity"] = current_jury.intensity
        info["jury_model_ids"] = list(current_jury.model_ids)
        info["jury_model_family_counts"] = dict(current_jury.model_family_counts)
        info["jury_actual_consensus"] = current_jury.actual_consensus
    return info
