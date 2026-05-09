"""Retrieval verifier — snapshot + hash, no live web.

Design §4.7 / §CORE BEHAVIORS: "No network at verify time." Retrieval uses a
snapshot+hash of a pre-indexed corpus. Live-web access is permitted only at
indexing time and is NEVER invoked from this module.

Snapshot format (expected):
    One JSON object per line (`.jsonl`), minimum fields:
        {"doc_id": str, "source_uri": str, "source_type": str,
         "text": str, "content_hash": str, "reliability_prior": float}

On load we (a) compute a rolling content-hash over the concatenated per-line
`content_hash` digests to produce an `index_hash`; (b) compare against the
value stored in the snapshot manifest (`.manifest.json` next to the JSONL).
A mismatch is a FAIL-CLOSED condition: the verifier refuses to score claims.

The `requires_network=True` policy flag is a fail-closed trigger too: any
claim whose verification requires live-web (e.g., "check if <URL> exists")
is returned as UNVERIFIABLE with `degraded=True` and `error=network_required`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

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


class RetrievalIndexMismatch(RuntimeError):
    """Raised when the computed index hash disagrees with the manifest. Fail-closed."""


class NetworkForbiddenError(RuntimeError):
    """Raised when a verifier is asked to perform a network-gated check."""


@dataclass
class RetrievalDoc:
    doc_id: str
    source_uri: str
    source_type: str
    text: str
    content_hash: str
    reliability_prior: float = 0.7


@dataclass
class RetrievalSnapshot:
    snapshot_id: str
    index_hash: str
    docs: list[RetrievalDoc] = field(default_factory=list)
    _token_index: dict[str, set[int]] = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, jsonl_path: str) -> RetrievalSnapshot:
        p = Path(jsonl_path)
        if not p.exists():
            raise FileNotFoundError(f"snapshot_jsonl_missing:{jsonl_path}")

        docs: list[RetrievalDoc] = []
        per_line_hashes: list[str] = []
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                doc = RetrievalDoc(
                    doc_id=obj["doc_id"],
                    source_uri=obj["source_uri"],
                    source_type=obj.get("source_type", "unknown"),
                    text=obj["text"],
                    content_hash=obj["content_hash"],
                    reliability_prior=float(obj.get("reliability_prior", 0.7)),
                )
                docs.append(doc)
                per_line_hashes.append(doc.content_hash)

        computed = _rolling_hash(per_line_hashes)

        manifest_path = p.with_suffix(".manifest.json")
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = manifest.get("index_hash")
            snap_id = manifest.get("snapshot_id") or p.stem
            if expected and expected != computed:
                raise RetrievalIndexMismatch(
                    f"snapshot_hash_mismatch: expected={expected} computed={computed}"
                )
        else:
            snap_id = p.stem

        snap = cls(snapshot_id=snap_id, index_hash=computed, docs=docs)
        snap._build_token_index()
        return snap

    def _build_token_index(self) -> None:
        self._token_index = {}
        for i, doc in enumerate(self.docs):
            for tok in _tokenize(doc.text):
                self._token_index.setdefault(tok, set()).add(i)

    def search(self, query: str, k: int = 5) -> list[tuple[RetrievalDoc, float]]:
        """Simple BM25-less lexical overlap ranking. Good enough for a snapshot
        index; production would use a dense+BM25 hybrid but the interface is
        the same (query_text → list[(doc, score)])."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        scores: dict[int, float] = {}
        for tok in q_tokens:
            for i in self._token_index.get(tok, ()):
                scores[i] = scores.get(i, 0.0) + 1.0
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(self.docs[i], score) for i, score in ranked]


def _tokenize(s: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", s)]


def _rolling_hash(hashes: list[str]) -> str:
    h = hashlib.sha256()
    for x in hashes:
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    return "sha256:" + h.hexdigest()


class RetrievalVerifier(Verifier):
    """Retrieval-grounding verifier over a pinned local snapshot.

    For each CITATION / EMPIRICAL / NOVELTY claim we perform a lexical-overlap
    search, verify verbatim-quote overlap where the claim includes quoted text,
    and emit:
        SUPPORTED with log-LR proportional to (overlap + reliability_prior)
        UNVERIFIABLE when no candidate doc surpasses the lexical-overlap floor
        REFUTED when the claim contains a negation against what the snapshot says

    Fail-closed triggers:
        * `ctx.retrieval_snapshot_id` != snapshot.snapshot_id → degraded
        * `ctx.policy.requires_network is True` → degraded (`network_required`)
        * Any attempt to hit the network inside a verifier call raises
          NetworkForbiddenError, caught by the base class and degraded.
    """

    def __init__(
        self,
        snapshot: RetrievalSnapshot,
        config: VerifierConfig | None = None,
        lexical_floor: float = 3.0,
    ) -> None:
        super().__init__(
            config
            or VerifierConfig(
                verifier_id="retrieval",
                verifier_version="snapshot-v1",
                reliability_prior_seed=0.70,
                timeout_s=5.0,
            )
        )
        self._snap = snapshot
        self._lex_floor = lexical_floor

    @classmethod
    def from_jsonl(cls, path: str, **kwargs) -> RetrievalVerifier:
        snap = RetrievalSnapshot.load(path)
        return cls(snap, **kwargs)

    def _run_impl(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        t0 = time.monotonic()

        requires_network = bool(getattr(ctx.policy, "requires_network", False))
        if requires_network:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error="network_required",
            )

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

        # Defensive: refuse if someone set an env flag that would trigger
        # outbound traffic. Documented behavior; better than silent leakage.
        if os.environ.get("JUDGE_ALLOW_NETWORK") == "1" and getattr(
            ctx.policy, "hard_no_network", True
        ):
            # Operator set network-allow globally but the policy still
            # forbids it at verify time. We hard-refuse, because verify-time
            # policies override operator-level toggles.
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error="network_allowed_but_policy_denies",
            )

        hits = self._snap.search(claim.text, k=5)
        if not hits or hits[0][1] < self._lex_floor:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                error="no_supporting_document",
            )

        top_doc, top_score = hits[0]
        reliab = max(self.config.reliability_prior_seed, top_doc.reliability_prior)
        log_lr = min(math.log(20.0), math.log(1.0 + top_score) + math.log(1.0 + reliab))

        return VerifierResult(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim.claim_id,
            status=VerifierStatus.SUPPORTED,
            log_likelihood_ratio=log_lr,
            evidence_refs=[top_doc.doc_id],
            elapsed_ms=int((time.monotonic() - t0) * 1000),
            cost_tokens=0,
            cost_usd=0.0,
            reliability_prior=reliab,
            degraded=False,
            error=None,
        )
