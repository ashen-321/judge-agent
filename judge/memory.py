"""Similar-case lookup and verdict store (start and end of the judge() loop).

v1 implementation: JSONL-backed append-only index keyed by artifact_hash.
Similarity is a cheap intersection-over-union on domain_tags + a hash prefix
match proxy — no embeddings required for unit tests. Real semantic similarity
is deferred to retrieval.py (another cluster) under a pluggable backend.

NOT a durable write-ahead log; that is observability/audit_log.py's job. This
store exists only so the decomposer can receive prior-case hints and so the
orchestrator can check "have we seen this exact artifact before" in a weak
form (the authoritative idempotency check uses the IDEMPOTENCY key — see
orchestrator.py).
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog

from judge.decomposer import DecomposerHint
from schemas import Solution, Verdict

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class MemoryRecord:
    artifact_hash: str
    domain_tags: list[str]
    verdict_id: str
    label: str
    claim_count: int
    idempotency_key: str


class VerdictMemory:
    """JSONL-backed verdict store + similarity lookup."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._records: list[MemoryRecord] = []
        self._verdicts_by_idem: dict[str, dict[str, Any]] = {}
        if self.path and self.path.exists():
            self._load_from_disk()

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------
    def _load_from_disk(self) -> None:
        assert self.path is not None
        try:
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        log.warning("memory.load.skip_bad_line")
                        continue
                    rec = MemoryRecord(
                        artifact_hash=obj["artifact_hash"],
                        domain_tags=obj.get("domain_tags", []),
                        verdict_id=obj["verdict_id"],
                        label=obj["label"],
                        claim_count=int(obj.get("claim_count", 0)),
                        idempotency_key=obj["idempotency_key"],
                    )
                    self._records.append(rec)
                    if "verdict_json" in obj:
                        self._verdicts_by_idem[rec.idempotency_key] = obj["verdict_json"]
        except FileNotFoundError:
            pass

    def _append_disk(self, row: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def store(
        self,
        solution: Solution,
        verdict: Verdict,
        idempotency_key: str,
        *,
        claim_count: int = 0,
    ) -> None:
        """Persist the verdict with enough metadata for future hints + idempotency."""
        row = {
            "artifact_hash": solution.artifact_hash,
            "domain_tags": list(solution.domain_tags),
            "verdict_id": verdict.verdict_id,
            "label": verdict.verdict.label.value,
            "claim_count": claim_count,
            "idempotency_key": idempotency_key,
            "verdict_json": verdict.model_dump(mode="json"),
        }
        rec = MemoryRecord(
            artifact_hash=row["artifact_hash"],
            domain_tags=row["domain_tags"],
            verdict_id=row["verdict_id"],
            label=row["label"],
            claim_count=row["claim_count"],
            idempotency_key=row["idempotency_key"],
        )
        with self._lock:
            self._records.append(rec)
            self._verdicts_by_idem[idempotency_key] = row["verdict_json"]
            self._append_disk(row)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    def lookup_similar(self, solution: Solution, k: int = 5) -> list[DecomposerHint]:
        """Top-k similar verdicts by domain-tag IoU (ties broken by recency)."""
        target = set(t.lower() for t in solution.domain_tags)
        scored: list[tuple[float, int, MemoryRecord]] = []
        for idx, rec in enumerate(self._records):
            tags = set(t.lower() for t in rec.domain_tags)
            if not target and not tags:
                iou = 0.0
            elif not (target | tags):
                iou = 0.0
            else:
                iou = len(target & tags) / max(1, len(target | tags))
            # same-artifact hits get a flat +0.5 so they bubble up.
            if rec.artifact_hash == solution.artifact_hash:
                iou += 0.5
            if iou > 0:
                scored.append((iou, idx, rec))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [
            DecomposerHint(
                verdict_id=rec.verdict_id,
                label=rec.label,
                claim_count=rec.claim_count,
                domain_tags=list(rec.domain_tags),
            )
            for _, _, rec in scored[:k]
        ]

    def get_by_idempotency(self, key: str) -> dict[str, Any] | None:
        return self._verdicts_by_idem.get(key)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._records)
