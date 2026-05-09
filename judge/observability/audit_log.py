"""Hash-chained append-only verdict ledger (v5 §TRUST, §OBSERVABILITY).

Contract
--------
    verdict_hash = sha256(canonical_json_bytes + prev_hash_bytes)

Any tamper to a stored verdict payload (or to the reported prev_hash) breaks
the chain at the next `verify_chain()` call. The first record's prev_hash is
the literal 64-character string of zeroes.

Backends
--------
- ``JSONLAuditLog`` — newline-delimited JSON file; the default.
- ``S3AuditLog``   — object-storage stub that exposes the same contract;
  acts as an in-memory store until the S3 client is wired.

Neither backend deletes records (emit only). Both are thread-safe.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol


GENESIS_PREV_HASH = "0" * 64


def _canonical_json(obj: Any) -> bytes:
    """Deterministic JSON serialization for hashing.

    sort_keys so field order cannot shift the hash; no whitespace; UTF-8.
    Verdicts serialized through pydantic's ``model_dump(mode="json")`` land
    here already — but we re-serialize defensively.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def compute_verdict_hash(verdict_payload: dict[str, Any], prev_hash: str) -> str:
    """Compute sha256(canonical_json_bytes + prev_hash_bytes).

    `verdict_payload` is the verdict body to be persisted. Any existing
    ``verdict_hash`` and ``prev_hash`` fields inside ``provenance`` are
    stripped before hashing so the hash covers content only.
    """
    payload = _copy_without_chain(verdict_payload)
    canon = _canonical_json(payload)
    prev_bytes = prev_hash.encode("utf-8")
    return hashlib.sha256(canon + prev_bytes).hexdigest()


def _copy_without_chain(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    prov = dict(out.get("provenance") or {})
    prov.pop("verdict_hash", None)
    prov.pop("prev_hash", None)
    if prov:
        out["provenance"] = prov
    else:
        out.pop("provenance", None)
    return out


# --- Backend protocol --------------------------------------------------------


class AuditLogBackend(Protocol):
    def append_record(self, record: dict[str, Any]) -> None: ...
    def iter_records(self) -> Iterable[dict[str, Any]]: ...


# --- Core API ---------------------------------------------------------------


@dataclass
class AuditRecord:
    verdict_id: str
    verdict_hash: str
    prev_hash: str
    payload: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict_id": self.verdict_id,
            "verdict_hash": self.verdict_hash,
            "prev_hash": self.prev_hash,
            "payload": self.payload,
        }


class AuditLog:
    """Hash-chained verdict ledger.

    Usage:
        log = AuditLog(JSONLAuditLog(path))
        vh = log.append(verdict_payload)   # returns the computed verdict_hash

    The payload submitted via `append()` need not already contain the hash
    fields; `append()` computes them, stamps them into a copy of the payload
    under `provenance`, and persists the stamped record. The caller can
    either use the returned hash or read the stamped copy back from storage.
    """

    def __init__(self, backend: AuditLogBackend) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._tip: str = self._latest_hash_from_backend()

    def _latest_hash_from_backend(self) -> str:
        last: str = GENESIS_PREV_HASH
        for rec in self._backend.iter_records():
            last = rec["verdict_hash"]
        return last

    def latest_hash(self) -> str:
        with self._lock:
            return self._tip

    def append(self, verdict_payload: dict[str, Any]) -> str:
        """Append a verdict. Returns the computed verdict_hash."""
        with self._lock:
            prev = self._tip
            vh = compute_verdict_hash(verdict_payload, prev)
            verdict_id = verdict_payload.get("verdict_id") or vh[:26]
            stamped = dict(verdict_payload)
            prov = dict(stamped.get("provenance") or {})
            prov["prev_hash"] = prev
            prov["verdict_hash"] = vh
            stamped["provenance"] = prov
            record = AuditRecord(
                verdict_id=verdict_id, verdict_hash=vh, prev_hash=prev, payload=stamped
            ).as_dict()
            self._backend.append_record(record)
            self._tip = vh
            return vh

    def verify_chain(self) -> tuple[bool, int, str | None]:
        """Walk the ledger and confirm the chain is intact.

        Returns (ok, records_checked, first_bad_verdict_hash_or_None).
        """
        prev = GENESIS_PREV_HASH
        n = 0
        for rec in self._backend.iter_records():
            n += 1
            expected = compute_verdict_hash(rec["payload"], prev)
            if expected != rec["verdict_hash"] or rec["prev_hash"] != prev:
                return False, n, rec["verdict_hash"]
            prev = rec["verdict_hash"]
        return True, n, None


# --- Backends ---------------------------------------------------------------


class JSONLAuditLog:
    """Newline-delimited JSON backend.

    Lookup is O(N) by design — an audit log is append-heavy, read-rare, and
    durability comes from the underlying filesystem / object store. If
    operators need fast lookup, they should index via a side table.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            path = os.environ.get("AUDIT_LOG_PATH", "./data/audit_log.jsonl")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self.path.exists():
            self.path.touch()

    def append_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":"), default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def iter_records(self) -> Iterable[dict[str, Any]]:
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


class S3AuditLog:
    """Object-storage stub.

    Contract-compatible with ``JSONLAuditLog`` for tests; a real deployment
    would wire boto3 and use an append-only prefix with strong consistency
    (S3 Object Lambda + manifest shard).
    """

    def __init__(self, bucket: str | None = None, prefix: str = "judge-audit/") -> None:
        self.bucket = bucket or os.environ.get("AUDIT_LOG_S3_BUCKET", "judge-audit-default")
        self.prefix = prefix
        self._records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def append_record(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._records.append(dict(record))

    def iter_records(self) -> Iterable[dict[str, Any]]:
        with self._lock:
            for rec in list(self._records):
                yield rec
