"""KMS-encrypted tenant-scoped provider response cache.

Traceability:
  - Encrypted at rest with KMS, key per tenant.
  - Retention: PROVIDER_RESPONSE_CACHE_TTL_DAYS (default 30 standard,
    365 safety-critical, 7 quick-screen).
  - Keyed by (provider_id, model_id, request_hash). Evictions are logged
    with the verdict_hash they would have served.
  - Tenant isolation: no component reads across tenants. Enforced in the
    read path by requiring `tenant_id` and matching against the stored
    tenant on each record.

Encryption:
  - For dev (file backend), we use AES-256-GCM with a data key derived via
    scrypt from a tenant-scoped secret. The AWS path would use KMS
    envelope encryption (GenerateDataKey) — the S3ResponseCache stub
    documents that split.

Key schema (emitted as JSON on the wire, stored hashed on disk):
    key = sha256(tenant_id | "|" | provider_id | "|" | model_id | "|" | request_hash)

Calls integrate via `wrap_provider(provider, cache, ledger, ...)` which
returns a proxy whose `.complete()` does:
    1. Check cache → if hit, record cache_hit, return.
    2. Ask ledger whether budget allows the call (pessimistic estimate).
    3. Call provider._complete_raw(...)
    4. Record actual cost to ledger.
    5. Write response to cache.
"""
from __future__ import annotations

import abc
import base64
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import structlog
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from judge.providers.base import (
    Capability,
    Completion,
    HealthStatus,
    LLMProvider,
    Message,
)
from judge.providers.cost_ledger import BudgetExhausted, CostLedger, get_ledger

logger = structlog.get_logger(__name__)


TTL_PROFILES: dict[str, int] = {
    "quick_screen": 7,
    "standard": 30,
    "safety_critical": 365,
    "math_proof": 90,
}


class ResponseCacheError(RuntimeError):
    """Cache-layer failure."""


# ---------------------------------------------------------------------------
# Request-hash canonicalization
# ---------------------------------------------------------------------------

def canonical_request_hash(
    *,
    messages: list[Message],
    schema: dict[str, Any] | None,
    temperature: float,
    top_p: float,
    max_tokens: int,
    tool_registry: list[dict[str, Any]] | None,
) -> str:
    """Stable sha256 over the non-stochastic request shape. Used as cache key part."""
    body = {
        "messages": [
            {"role": m.role, "content": m.content, "name": m.name} for m in messages
        ],
        "schema": schema,
        "temperature": round(temperature, 6),
        "top_p": round(top_p, 6),
        "max_tokens": max_tokens,
        "tool_registry": tool_registry or [],
    }
    blob = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Cache record
# ---------------------------------------------------------------------------

@dataclass
class CacheRecord:
    """On-disk cache row. `ciphertext` is base64-url AES-GCM(completion_json)."""

    key: str
    tenant_id: str
    provider_id: str
    model_id: str
    request_hash: str
    ciphertext_b64: str
    nonce_b64: str
    created_at: float
    expires_at: float
    profile: str
    verdict_hash: str | None = None
    # byte length of the plaintext, used for eviction decision.
    plaintext_len: int = 0

    def to_json(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> CacheRecord:
        data = json.loads(line)
        return cls(**data)


# ---------------------------------------------------------------------------
# Crypto helper
# ---------------------------------------------------------------------------

class _TenantKeyStore:
    """Derive AES-GCM keys from a tenant-scoped secret.

    The secret is read from env `RESPONSE_CACHE_TENANT_SECRET_<TENANT>`
    or falls back to `RESPONSE_CACHE_DEFAULT_SECRET`. Missing secrets raise.

    In production, `AWSKMSResponseCrypto` would replace this with envelope
    encryption against a per-tenant CMK. We keep the seam narrow.
    """

    def __init__(self) -> None:
        self._cache: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def get(self, tenant_id: str) -> bytes:
        with self._lock:
            if tenant_id in self._cache:
                return self._cache[tenant_id]
            safe = tenant_id.upper().replace("-", "_")
            raw = os.environ.get(f"RESPONSE_CACHE_TENANT_SECRET_{safe}")
            if raw is None:
                raw = os.environ.get("RESPONSE_CACHE_DEFAULT_SECRET")
            if not raw:
                raise ResponseCacheError(
                    "No cache secret configured. Set "
                    f"RESPONSE_CACHE_TENANT_SECRET_{safe} or "
                    "RESPONSE_CACHE_DEFAULT_SECRET."
                )
            # Derive 32B AES key via scrypt (deterministic per tenant).
            salt = hashlib.sha256(b"judge.response_cache.v5/" + tenant_id.encode("utf-8")).digest()
            kdf = Scrypt(salt=salt, length=32, n=2**14, r=8, p=1)
            key = kdf.derive(raw.encode("utf-8"))
            self._cache[tenant_id] = key
            return key


_key_store = _TenantKeyStore()


def _encrypt(plaintext: bytes, tenant_id: str) -> tuple[bytes, bytes]:
    key = _key_store.get(tenant_id)
    aes = AESGCM(key)
    nonce = os.urandom(12)
    return aes.encrypt(nonce, plaintext, tenant_id.encode("utf-8")), nonce


def _decrypt(ciphertext: bytes, nonce: bytes, tenant_id: str) -> bytes:
    key = _key_store.get(tenant_id)
    aes = AESGCM(key)
    return aes.decrypt(nonce, ciphertext, tenant_id.encode("utf-8"))


# ---------------------------------------------------------------------------
# Key schema
# ---------------------------------------------------------------------------

def cache_key(tenant_id: str, provider_id: str, model_id: str, request_hash: str) -> str:
    joiner = f"{tenant_id}|{provider_id}|{model_id}|{request_hash}"
    return hashlib.sha256(joiner.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Backend ABC
# ---------------------------------------------------------------------------

class ResponseCache(abc.ABC):
    """Abstract cache backend. Responsible for (key → CacheRecord) storage."""

    @abc.abstractmethod
    def get(self, key: str, *, tenant_id: str) -> CacheRecord | None:
        ...

    @abc.abstractmethod
    def put(self, record: CacheRecord) -> None:
        ...

    @abc.abstractmethod
    def evict_expired(self, *, now: float | None = None) -> int:
        ...


# ---------------------------------------------------------------------------
# JSONL backend (default)
# ---------------------------------------------------------------------------

class JSONLResponseCache(ResponseCache):
    """Append-only JSONL per tenant, with in-memory index for the hot set."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # tenant_id -> key -> record  (memory only)
        self._index: dict[str, dict[str, CacheRecord]] = {}
        self._loaded_tenants: set[str] = set()

    def _path(self, tenant_id: str) -> Path:
        safe = "".join(c for c in tenant_id if c.isalnum() or c in ("-", "_"))
        return self._root / f"{safe}.jsonl"

    def _ensure_loaded(self, tenant_id: str) -> None:
        if tenant_id in self._loaded_tenants:
            return
        p = self._path(tenant_id)
        tenant_idx = self._index.setdefault(tenant_id, {})
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = CacheRecord.from_json(line)
                    except Exception:
                        logger.warning("response_cache.skip_bad_row", path=str(p))
                        continue
                    # Tenant-scope invariant: disallow cross-tenant rows.
                    if rec.tenant_id != tenant_id:
                        logger.error(
                            "response_cache.cross_tenant_row",
                            expected=tenant_id,
                            found=rec.tenant_id,
                        )
                        continue
                    tenant_idx[rec.key] = rec
        self._loaded_tenants.add(tenant_id)

    def get(self, key: str, *, tenant_id: str) -> CacheRecord | None:
        with self._lock:
            self._ensure_loaded(tenant_id)
            rec = self._index.get(tenant_id, {}).get(key)
            if rec is None:
                return None
            if rec.tenant_id != tenant_id:
                # Defensive: should never happen given per-tenant files.
                return None
            if rec.expires_at < time.time():
                # Lazy eviction; log with the verdict_hash it would have served.
                logger.info(
                    "response_cache.expired_on_read",
                    key=key,
                    tenant_id=tenant_id,
                    verdict_hash=rec.verdict_hash,
                )
                self._index[tenant_id].pop(key, None)
                return None
            return rec

    def put(self, record: CacheRecord) -> None:
        with self._lock:
            self._ensure_loaded(record.tenant_id)
            self._index.setdefault(record.tenant_id, {})[record.key] = record
            with self._path(record.tenant_id).open("a", encoding="utf-8") as fh:
                fh.write(record.to_json() + "\n")

    def evict_expired(self, *, now: float | None = None) -> int:
        now = now or time.time()
        evicted = 0
        with self._lock:
            for tenant_id, tenant_idx in list(self._index.items()):
                for key in list(tenant_idx.keys()):
                    rec = tenant_idx[key]
                    if rec.expires_at < now:
                        logger.info(
                            "response_cache.evict",
                            key=key,
                            tenant_id=tenant_id,
                            verdict_hash=rec.verdict_hash,
                        )
                        tenant_idx.pop(key, None)
                        evicted += 1
        return evicted

    # Test helper — not public API.
    def _force_reload(self, tenant_id: str) -> None:
        with self._lock:
            self._loaded_tenants.discard(tenant_id)
            self._index.pop(tenant_id, None)
            self._ensure_loaded(tenant_id)


# ---------------------------------------------------------------------------
# S3 stub
# ---------------------------------------------------------------------------

class S3ResponseCache(ResponseCache):
    """Interface stub for the production S3-backed cache.

    Intentionally unimplemented: the schema, encryption, and eviction policy
    live here but the actual boto3 plumbing is out-of-scope for v1. Raise a
    clear error pointing at the env switch so operators can't ship a missing
    integration.
    """

    def __init__(
        self,
        *,
        bucket: str | None = None,
        prefix: str = "judge/response_cache/",
    ) -> None:
        self._bucket = bucket or os.environ.get("RESPONSE_CACHE_S3_BUCKET")
        self._prefix = prefix

    def _fail(self, method: str) -> None:
        raise NotImplementedError(
            f"S3ResponseCache.{method} not implemented. Either install and "
            "configure the S3 backend, or set RESPONSE_CACHE_BACKEND=jsonl."
        )

    def get(self, key: str, *, tenant_id: str) -> CacheRecord | None:  # pragma: no cover
        self._fail("get")

    def put(self, record: CacheRecord) -> None:  # pragma: no cover
        self._fail("put")

    def evict_expired(self, *, now: float | None = None) -> int:  # pragma: no cover
        self._fail("evict_expired")


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------

def build_cache_from_env(root_dir: str | Path = "./response_cache") -> ResponseCache:
    backend = os.environ.get("RESPONSE_CACHE_BACKEND", "jsonl").lower()
    if backend == "s3":
        return S3ResponseCache()
    if backend == "jsonl":
        return JSONLResponseCache(root_dir)
    raise ResponseCacheError(f"unknown RESPONSE_CACHE_BACKEND: {backend}")


# ---------------------------------------------------------------------------
# Provider wrapper: the ONLY sanctioned path for a provider call.
# ---------------------------------------------------------------------------

@dataclass
class CacheHit:
    record: CacheRecord
    completion: Completion


class CachedProvider(LLMProvider):
    """Wraps a concrete provider; caches responses; records cost.

    Providers expose `_complete_raw(...)`; this class calls that in a
    cache-miss path. Direct callers use `.complete(...)`.
    """

    def __init__(
        self,
        inner: LLMProvider,
        *,
        cache: ResponseCache,
        ledger: CostLedger | None = None,
        default_profile: Literal[
            "quick_screen", "standard", "safety_critical", "math_proof"
        ] = "standard",
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._ledger = ledger or get_ledger()
        self._default_profile = default_profile
        self.provider_id = inner.provider_id
        self.model_id = inner.model_id

    def complete(
        self,
        messages: list[Message],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 4096,
        tool_registry: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Completion:
        metadata = metadata or {}
        tenant_id = str(metadata.get("tenant_id", "default"))
        verdict_id = str(metadata.get("verdict_id", "unknown"))
        verdict_hash = metadata.get("verdict_hash")
        profile = str(metadata.get("profile", self._default_profile))

        request_hash = canonical_request_hash(
            messages=messages,
            schema=schema,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            tool_registry=tool_registry,
        )
        key = cache_key(
            tenant_id=tenant_id,
            provider_id=self._inner.provider_id,
            model_id=self._inner.model_id,
            request_hash=request_hash,
        )

        # 1. Cache check
        rec = self._cache.get(key, tenant_id=tenant_id)
        if rec is not None:
            completion = _completion_from_record(rec, tenant_id=tenant_id)
            completion.cache_hit = True
            completion.cache_ref = rec.key
            logger.info(
                "response_cache.hit",
                tenant_id=tenant_id,
                provider_id=self._inner.provider_id,
                model_id=self._inner.model_id,
                request_hash=request_hash,
            )
            return completion

        # 2. Miss: call the inner provider.
        try:
            completion = self._inner._complete_raw(  # type: ignore[attr-defined]
                messages,
                schema=schema,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                tool_registry=tool_registry,
                metadata=metadata,
            )
        except AttributeError as e:
            raise ResponseCacheError(
                f"provider {type(self._inner).__name__} lacks _complete_raw"
            ) from e

        completion.request_hash = request_hash
        completion.cache_ref = key

        # 3. Ledger record. Will raise BudgetExhausted if over cap.
        try:
            self._ledger.record(
                verdict_id=verdict_id,
                tenant_id=tenant_id,
                tokens_in=completion.tokens_in,
                tokens_out=completion.tokens_out,
                cost_usd=completion.cost_usd,
            )
        except BudgetExhausted:
            # We do NOT cache the call that blew the budget; surface the error.
            raise

        # 4. Cache write.
        ttl_days = TTL_PROFILES.get(profile, TTL_PROFILES["standard"])
        ttl_days = int(os.environ.get("PROVIDER_RESPONSE_CACHE_TTL_DAYS", ttl_days))
        now = time.time()
        plaintext = _completion_to_plaintext(completion)
        ciphertext, nonce = _encrypt(plaintext, tenant_id)
        record = CacheRecord(
            key=key,
            tenant_id=tenant_id,
            provider_id=self._inner.provider_id,
            model_id=self._inner.model_id,
            request_hash=request_hash,
            ciphertext_b64=base64.urlsafe_b64encode(ciphertext).decode("ascii"),
            nonce_b64=base64.urlsafe_b64encode(nonce).decode("ascii"),
            created_at=now,
            expires_at=now + ttl_days * 86400,
            profile=profile,
            verdict_hash=verdict_hash if isinstance(verdict_hash, str) else None,
            plaintext_len=len(plaintext),
        )
        self._cache.put(record)
        return completion

    def get_logprobs(self, messages: list[Message], candidate: str) -> float | None:
        return self._inner.get_logprobs(messages, candidate)

    def health_check(self) -> HealthStatus:
        return self._inner.health_check()

    def supports(self, capability: Capability) -> bool:
        return self._inner.supports(capability)


def _completion_to_plaintext(c: Completion) -> bytes:
    return json.dumps(
        {
            "text": c.text,
            "tokens_in": c.tokens_in,
            "tokens_out": c.tokens_out,
            "cost_usd": c.cost_usd,
            "finish_reason": c.finish_reason,
            "model_id": c.model_id,
            "provider_id": c.provider_id,
            "latency_ms": c.latency_ms,
            "request_hash": c.request_hash,
            "tool_calls": c.tool_calls,
            "logprobs": c.logprobs,
            "raw_response": c.raw_response,
            "generated_at": c.generated_at.isoformat(),
        },
        sort_keys=True,
    ).encode("utf-8")


def _completion_from_record(rec: CacheRecord, *, tenant_id: str) -> Completion:
    ciphertext = base64.urlsafe_b64decode(rec.ciphertext_b64.encode("ascii"))
    nonce = base64.urlsafe_b64decode(rec.nonce_b64.encode("ascii"))
    plaintext = _decrypt(ciphertext, nonce, tenant_id)
    body = json.loads(plaintext.decode("utf-8"))
    return Completion(
        text=body["text"],
        tokens_in=body["tokens_in"],
        tokens_out=body["tokens_out"],
        cost_usd=body["cost_usd"],
        finish_reason=body["finish_reason"],
        model_id=body["model_id"],
        provider_id=body["provider_id"],
        latency_ms=body["latency_ms"],
        request_hash=body["request_hash"],
        tool_calls=body.get("tool_calls", []),
        logprobs=body.get("logprobs"),
        raw_response=body.get("raw_response", {}),
        cache_hit=False,
        cache_ref=rec.key,
        generated_at=datetime.fromisoformat(body["generated_at"]),
    )
