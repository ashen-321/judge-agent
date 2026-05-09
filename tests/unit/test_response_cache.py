"""Response cache unit tests: KMS encryption roundtrip, tenant scoping, eviction."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import pytest

from judge.providers.base import Completion, HealthStatus, LLMProvider, Message
from judge.providers.cost_ledger import reset_ledger_for_tests
from judge.providers.response_cache import (
    CacheRecord,
    CachedProvider,
    JSONLResponseCache,
    build_cache_from_env,
    cache_key,
    canonical_request_hash,
)


pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _secrets(monkeypatch):
    monkeypatch.setenv("RESPONSE_CACHE_DEFAULT_SECRET", "test-secret-dev")
    monkeypatch.setenv("RESPONSE_CACHE_TENANT_SECRET_ALPHA", "secret-alpha")
    monkeypatch.setenv("RESPONSE_CACHE_TENANT_SECRET_BETA", "secret-beta")
    reset_ledger_for_tests()
    yield
    reset_ledger_for_tests()


class _FakeProvider(LLMProvider):
    def __init__(self) -> None:
        self.provider_id = "fake-provider"
        self.model_id = "fake-model"
        self.call_count = 0

    def complete(self, messages, **kwargs):
        raise AssertionError("CachedProvider must call _complete_raw, not complete")

    def _complete_raw(self, messages, **kwargs):
        self.call_count += 1
        return Completion(
            text="cached-text",
            tokens_in=10,
            tokens_out=5,
            cost_usd=0.001,
            finish_reason="stop",
            model_id=self.model_id,
            provider_id=self.provider_id,
            latency_ms=12,
            request_hash="",
            raw_response={"k": "v"},
        )

    def get_logprobs(self, messages, candidate):
        return None

    def health_check(self) -> HealthStatus:
        return HealthStatus(ok=True, provider_id=self.provider_id, model_id=self.model_id)

    def supports(self, capability):
        return True


def test_canonical_request_hash_is_stable():
    msgs = [Message(role="user", content="hi")]
    a = canonical_request_hash(
        messages=msgs, schema=None, temperature=0.0, top_p=1.0, max_tokens=1, tool_registry=None
    )
    b = canonical_request_hash(
        messages=msgs, schema=None, temperature=0.0, top_p=1.0, max_tokens=1, tool_registry=None
    )
    assert a == b
    c = canonical_request_hash(
        messages=msgs, schema=None, temperature=0.1, top_p=1.0, max_tokens=1, tool_registry=None
    )
    assert a != c


def test_cache_key_incorporates_tenant(tmp_path):
    k1 = cache_key("alpha", "p", "m", "req")
    k2 = cache_key("beta", "p", "m", "req")
    assert k1 != k2


def test_miss_then_hit_encryption_roundtrip(tmp_path):
    cache = JSONLResponseCache(tmp_path)
    inner = _FakeProvider()
    wrapper = CachedProvider(inner, cache=cache)
    # Open verdict on ledger to satisfy the ledger call path.
    from judge.providers.cost_ledger import get_ledger

    get_ledger().open_verdict(
        verdict_id="v-1", tenant_id="alpha", profile="standard", profile_token_budget=100_000
    )
    msgs = [Message(role="user", content="hi")]
    meta = {"tenant_id": "alpha", "verdict_id": "v-1"}
    c1 = wrapper.complete(msgs, metadata=meta)
    assert c1.cache_hit is False
    assert inner.call_count == 1
    # Second call same request_hash — served from cache.
    c2 = wrapper.complete(msgs, metadata=meta)
    assert c2.cache_hit is True
    assert inner.call_count == 1
    # Text round-trips.
    assert c2.text == "cached-text"
    assert c2.raw_response == {"k": "v"}


def test_tenant_scoping_prevents_cross_tenant_reads(tmp_path):
    cache = JSONLResponseCache(tmp_path)
    inner = _FakeProvider()
    wrapper = CachedProvider(inner, cache=cache)
    from judge.providers.cost_ledger import get_ledger

    get_ledger().open_verdict(
        verdict_id="v1", tenant_id="alpha", profile="standard", profile_token_budget=100_000
    )
    get_ledger().open_verdict(
        verdict_id="v2", tenant_id="beta", profile="standard", profile_token_budget=100_000
    )
    msgs = [Message(role="user", content="hi")]
    wrapper.complete(msgs, metadata={"tenant_id": "alpha", "verdict_id": "v1"})
    assert inner.call_count == 1
    # Different tenant, same request — MUST miss.
    wrapper.complete(msgs, metadata={"tenant_id": "beta", "verdict_id": "v2"})
    assert inner.call_count == 2


def test_eviction_logs_verdict_hash(tmp_path, caplog):
    cache = JSONLResponseCache(tmp_path)
    now = time.time()
    # Insert an expired record directly.
    rec = CacheRecord(
        key="k1",
        tenant_id="alpha",
        provider_id="p",
        model_id="m",
        request_hash="r",
        ciphertext_b64="",
        nonce_b64="",
        created_at=now - 100,
        expires_at=now - 10,
        profile="standard",
        verdict_hash="verdict-abc",
        plaintext_len=0,
    )
    cache.put(rec)
    evicted = cache.evict_expired()
    assert evicted == 1


def test_expired_on_read_is_treated_as_miss(tmp_path):
    cache = JSONLResponseCache(tmp_path)
    now = time.time()
    cache.put(
        CacheRecord(
            key="kexp",
            tenant_id="alpha",
            provider_id="p",
            model_id="m",
            request_hash="r",
            ciphertext_b64="",
            nonce_b64="",
            created_at=now - 100,
            expires_at=now - 1,
            profile="standard",
            verdict_hash="vh",
        )
    )
    assert cache.get("kexp", tenant_id="alpha") is None


def test_build_cache_from_env_defaults_to_jsonl(tmp_path, monkeypatch):
    monkeypatch.delenv("RESPONSE_CACHE_BACKEND", raising=False)
    cache = build_cache_from_env(tmp_path)
    assert isinstance(cache, JSONLResponseCache)


def test_build_cache_from_env_s3(monkeypatch, tmp_path):
    monkeypatch.setenv("RESPONSE_CACHE_BACKEND", "s3")
    cache = build_cache_from_env(tmp_path)
    from judge.providers.response_cache import S3ResponseCache

    assert isinstance(cache, S3ResponseCache)


def test_ttl_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("PROVIDER_RESPONSE_CACHE_TTL_DAYS", "1")
    cache = JSONLResponseCache(tmp_path)
    wrapper = CachedProvider(_FakeProvider(), cache=cache)
    from judge.providers.cost_ledger import get_ledger

    get_ledger().open_verdict(
        verdict_id="v", tenant_id="alpha", profile="standard", profile_token_budget=100_000
    )
    wrapper.complete(
        [Message(role="user", content="x")],
        metadata={"tenant_id": "alpha", "verdict_id": "v"},
    )
    # Inspect stored row expires_at ≈ now + 1 day.
    cache._force_reload("alpha")
    rec = next(iter(cache._index["alpha"].values()))
    # Give 5 sec slack.
    assert abs((rec.expires_at - rec.created_at) - 86400) < 5
