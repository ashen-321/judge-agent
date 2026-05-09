"""Novelty verifier — prior-art search over the retrieval snapshot.

Design §5.1 Axis 4 "Novelty" and §7.2 worked-example: the novelty axis
scores how differentiated a claim is from prior art. Operationally:
    * n-gram overlap at the shingle level (default 5-gram shingles);
    * token-set Jaccard coefficient as a complementary measure;
    * the maximum similarity across prior-art docs becomes the
      "near-duplicate" score.

Outputs:
    * REFUTED if max similarity > `duplicate_threshold` (claim is NOT novel).
    * SUPPORTED if max similarity < `novel_threshold` (claim IS novel).
    * CONTESTED for the band between the two thresholds — the debate layer
      can escalate.

This is a deliberately shallow near-duplicate stub: it uses lexical features
only. A production novelty verifier would add semantic embeddings and a
claim-graph diff, as noted in §5.1's "Pitfalls" column ("False novelty from
narrow corpora"). The thresholds are seeds and are expected to be overwritten
by the calibration artifact's learned values.
"""
from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING

from schemas.evidence import VerifierResult, VerifierStatus

from judge.verifiers.base import (
    Context,
    Blackboard,
    Verifier,
    VerifierConfig,
    degraded_result,
)
from judge.verifiers.retrieval import RetrievalSnapshot, _tokenize

if TYPE_CHECKING:
    from schemas.claim import Claim

log = logging.getLogger(__name__)


def _ngram_shingles(tokens: list[str], n: int = 5) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class NoveltyVerifier(Verifier):
    """Prior-art near-duplicate scan over the pinned retrieval snapshot."""

    def __init__(
        self,
        snapshot: RetrievalSnapshot,
        config: VerifierConfig | None = None,
        *,
        novel_threshold: float = 0.05,
        duplicate_threshold: float = 0.35,
        shingle_n: int = 5,
    ) -> None:
        super().__init__(
            config
            or VerifierConfig(
                verifier_id="novelty",
                verifier_version="shingle-v1",
                reliability_prior_seed=0.60,
                timeout_s=5.0,
            )
        )
        self._snap = snapshot
        self._novel = novel_threshold
        self._dup = duplicate_threshold
        self._n = shingle_n

    def _run_impl(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        t0 = time.monotonic()
        pinned = getattr(ctx, "retrieval_snapshot_id", None)
        if pinned is not None and pinned != self._snap.snapshot_id:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error=f"snapshot_mismatch:{pinned}!={self._snap.snapshot_id}",
            )

        claim_tokens = _tokenize(claim.text)
        claim_shingles = _ngram_shingles(claim_tokens, n=self._n)
        claim_tokset = set(claim_tokens)

        if not claim_shingles and not claim_tokset:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error="empty_claim",
            )

        max_sim = 0.0
        matched_doc_id: str | None = None
        for doc in self._snap.docs:
            doc_tokens = _tokenize(doc.text)
            doc_shingles = _ngram_shingles(doc_tokens, n=self._n)
            doc_tokset = set(doc_tokens)
            shingle_sim = _jaccard(claim_shingles, doc_shingles)
            token_sim = _jaccard(claim_tokset, doc_tokset)
            sim = max(shingle_sim, token_sim)
            if sim > max_sim:
                max_sim = sim
                matched_doc_id = doc.doc_id

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if max_sim >= self._dup:
            return VerifierResult(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                status=VerifierStatus.REFUTED,
                log_likelihood_ratio=-math.log(20.0) * min(1.0, max_sim),
                evidence_refs=[matched_doc_id] if matched_doc_id else [],
                elapsed_ms=elapsed_ms,
                reliability_prior=self.config.reliability_prior_seed,
                degraded=False,
                error=f"near_duplicate:{max_sim:.3f}",
            )
        if max_sim <= self._novel:
            return VerifierResult(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                status=VerifierStatus.SUPPORTED,
                log_likelihood_ratio=math.log(1.5 + (1.0 - max_sim)),
                evidence_refs=[],
                elapsed_ms=elapsed_ms,
                reliability_prior=self.config.reliability_prior_seed,
                degraded=False,
            )
        # Mid-band: uncertain. Mark CONTESTED so the debate layer weighs in.
        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=VerifierStatus.CONTESTED,
            log_likelihood_ratio=0.0,
            evidence_refs=[matched_doc_id] if matched_doc_id else [],
            elapsed_ms=elapsed_ms,
            reliability_prior=self.config.reliability_prior_seed,
            degraded=False,
            error=f"contested_similarity:{max_sim:.3f}",
        )
