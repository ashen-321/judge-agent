"""Emitter: build final Verdict JSON; hash-chain; sign; persist; disclose.

v5 §CORE BEHAVIORS #7:
  verdict_hash = sha256(canonical_bytes + prev_hash)

v5 §TRUST:
  - Signature is ECDSA-P256 via judge/security/signing.py::VerdictSigner.
  - Append-only audit log via judge/observability/audit_log.py.
  - Disclosure redaction via judge/verdict/disclosure.py::DisclosureRedactor.

The emitter is the ONLY component that calls security/signing.py
(per deploy doc §TRUST). The orchestrator never signs or persists directly.

Canonical bytes for hashing/signing use a stable JSON serialization with
sorted keys and no whitespace — this is what replay_verdict.py expects.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import structlog

from judge.blackboard import Blackboard
from schemas import (
    AbstentionReport,
    AxisScore,
    Claim,
    ClaimDAG,
    Confidence,
    DisclosureTier,
    DominantUncertainty,
    Enhancement,
    Jury,
    Provenance,
    Rationale,
    Remediation,
    SubmissionProvenance,
    Verdict,
    VerdictLabel,
)
from schemas.verdict import LoadBearingClaim, VerdictCore

if TYPE_CHECKING:  # loose typing — other clusters own these modules
    from judge.observability.audit_log import AuditLog  # noqa: F401
    from judge.security.signing import VerdictSigner  # noqa: F401
    from judge.verdict.disclosure import DisclosureRedactor  # noqa: F401

log = structlog.get_logger(__name__)


# =============================================================================
# Canonicalization (determinism for hash + sign)
# =============================================================================
def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    """Sorted-keys, no-whitespace, UTF-8. Deterministic for any JSON-safe dict."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default).encode(
        "utf-8"
    )


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "value") and hasattr(obj, "name"):  # Enum
        return obj.value
    raise TypeError(f"not JSON-serializable: {type(obj)!r}")


def compute_verdict_hash(canonical_bytes: bytes, prev_hash: str | None) -> str:
    """verdict_hash = sha256(canonical_bytes + prev_hash)."""
    hasher = hashlib.sha256()
    hasher.update(canonical_bytes)
    if prev_hash:
        hasher.update(prev_hash.encode("utf-8"))
    return hasher.hexdigest()


# =============================================================================
# Helpers: default minimal structs when aggregation/verdict-head return None
# =============================================================================
def _default_verdict_core() -> VerdictCore:
    probs = {lbl: 0.25 for lbl in VerdictLabel}
    return VerdictCore(
        label=VerdictLabel.UNVERIFIED,
        label_probabilities=probs,
        point_estimate_S=0.0,
        S_lambda=0.0,
        interval_S={"lower": 0.0, "upper": 1.0, "method": "none", "alpha": 1.0},
        prediction_set_label={"set": [], "alpha": 1.0},
        agreement_invariant={"gap": None, "blocked": False},
    )


def _default_confidence() -> Confidence:
    return Confidence(
        score=0.0,
        aleatoric_approx=0.0,
        epistemic_approx=0.0,
        semantic_entropy_normalized=1.0,
        perturbation_stability=0.0,
        ood_flag=False,
        dominant_component=DominantUncertainty.EPISTEMIC,
    )


def _claim_graph_ref(dag: ClaimDAG) -> str:
    """Hash of the claim graph for the rationale."""
    serialized = json.dumps(
        [
            {
                "id": c.claim_id,
                "parent": c.parent_id,
                "type": c.type.value,
                "text": c.text,
                "load_bearing": c.load_bearing,
            }
            for c in dag.claims
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _load_bearing_rows(
    blackboard: Blackboard, load_bearing_claims: list[Claim]
) -> list[LoadBearingClaim]:
    rows: list[LoadBearingClaim] = []
    for claim in load_bearing_claims:
        rs = blackboard.verifier_results(claim.claim_id)
        evhashes: list[str] = []
        for r in rs:
            evhashes.extend(r.evidence_refs)
        rows.append(
            LoadBearingClaim(
                claim_id=claim.claim_id,
                verdict=blackboard.claim_status(claim.claim_id).value,
                evidence_hashes=evhashes,
                dissent=[],
            )
        )
    return rows


def _default_rationale(
    dag: ClaimDAG,
    blackboard: Blackboard,
    rationale: Rationale | None,
) -> Rationale:
    if isinstance(rationale, Rationale):
        return rationale
    lb = _load_bearing_rows(blackboard, blackboard.load_bearing())
    return Rationale(
        claim_graph_ref=_claim_graph_ref(dag),
        load_bearing_claims=lb,
        prose="",  # explainer is responsible for prose; emitter must not author.
        dissent_log=list(blackboard.dissent),
    )


# =============================================================================
# Submission provenance extraction
# =============================================================================
def _extract_submission(dag: ClaimDAG) -> SubmissionProvenance:
    if not dag.claims:
        raise ValueError("cannot emit verdict: empty claim DAG")
    return dag.claims[0].submission_provenance


# =============================================================================
# Emitter
# =============================================================================
def emit(
    *,
    ingest,
    dag: ClaimDAG,
    blackboard: Blackboard,
    axis_scores: list[AxisScore],
    verdict_core: VerdictCore | None,
    abstention: AbstentionReport,
    rationale: Rationale | None,
    jury: Jury,
    ctx,
    idempotency_key: str,
    prev_hash: str | None = None,
    signer: Any | None = None,
    audit_log: Any | None = None,
    disclosure_redactor: Any | None = None,
    disclosure_tier: DisclosureTier | None = None,
    remediation: list[Remediation] | None = None,
    enhancements: list[Enhancement] | None = None,
    confidence: Confidence | None = None,
    signals: dict[str, Any] | None = None,
    calibration_metadata: dict[str, Any] | None = None,
    uncertainty_decomposition: dict[str, Any] | None = None,
    faithfulness_audit: dict[str, Any] | None = None,
) -> Verdict:
    """Build → hash → sign → persist → disclose → return Verdict."""
    submission = _extract_submission(dag)
    core = verdict_core or _default_verdict_core()
    conf = confidence or _default_confidence()
    rat = _default_rationale(dag, blackboard, rationale)
    dtier = disclosure_tier or _disclosure_tier_from_policy(ctx.policy)

    verdict_id = f"v_{uuid.uuid4().hex[:24]}"
    pre_redaction_hash = getattr(ingest, "pre_redaction_artifact_hash", None)

    provenance_unsigned = Provenance(
        calibration_set_id=ctx.policy.calibration_set_id,
        code_version=ctx.code_version,
        verdict_hash="<pending>",
        prev_hash=prev_hash,
        signature=None,
        retrieval=None,
        provider_response_cache_ref=None,
        pre_redaction_artifact_hash=pre_redaction_hash if dtier == DisclosureTier.AUDITOR else None,
        submission=submission,
    )

    verdict = Verdict(
        verdict_id=verdict_id,
        verdict=core,
        confidence=conf,
        axes=list(axis_scores or []),
        rationale=rat,
        remediation=list(remediation or []),
        enhancements=list(enhancements or []),
        jury=jury,
        abstention=abstention,
        provenance=provenance_unsigned,
        disclosure_level=dtier,
        redactions_applied=[],
        signals=dict(signals or {"idempotency_key": idempotency_key, "flags": list(blackboard.flags)}),
        calibration_metadata=dict(calibration_metadata or {}),
        uncertainty_decomposition=dict(uncertainty_decomposition or {}),
        faithfulness_audit=faithfulness_audit,
    )

    # ---- compute hash over the canonical body minus the hash/signature slots --
    hashable_payload = _hashable_payload(verdict)
    canonical = _canonical_bytes(hashable_payload)
    verdict_hash = compute_verdict_hash(canonical, prev_hash)
    verdict.provenance.verdict_hash = verdict_hash

    # ---- sign ------------------------------------------------------
    if signer is not None and hasattr(signer, "sign"):
        try:
            signature = signer.sign(canonical)
            verdict.provenance.signature = signature
        except Exception as exc:
            log.warning("emit.signing_failed", error=str(exc))

    # ---- persist via audit log ------------------------------------
    if audit_log is not None and hasattr(audit_log, "append"):
        try:
            audit_log.append(verdict)
        except Exception as exc:
            log.warning("emit.audit_log_failed", error=str(exc))

    # ---- disclosure redaction -------------------------------------
    if disclosure_redactor is not None and hasattr(disclosure_redactor, "apply"):
        try:
            verdict, redactions = disclosure_redactor.apply(verdict, dtier)
            verdict.redactions_applied = list(redactions or [])
            verdict.disclosure_level = dtier
        except Exception as exc:
            log.warning("emit.disclosure_failed", error=str(exc))

    log.info(
        "emit.done",
        verdict_id=verdict.verdict_id,
        verdict_hash=verdict_hash,
        tier=dtier.value,
        prev_hash=prev_hash,
    )
    return verdict


def _hashable_payload(verdict: Verdict) -> dict[str, Any]:
    """Everything except the mutable hash/signature fields on provenance."""
    payload = verdict.model_dump(mode="json")
    prov = payload.get("provenance", {})
    prov = dict(prov)
    prov["verdict_hash"] = "<pending>"
    prov["signature"] = None
    payload["provenance"] = prov
    payload["redactions_applied"] = []
    return payload


def _disclosure_tier_from_policy(policy) -> DisclosureTier:
    raw = getattr(policy, "disclosure_tier", "operator")
    if isinstance(raw, DisclosureTier):
        return raw
    try:
        return DisclosureTier(str(raw))
    except Exception:
        return DisclosureTier.OPERATOR
