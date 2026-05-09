"""Drift-check unit tests: distance behaviour, alert, auto-quarantine."""
from __future__ import annotations

from unittest import mock

import pytest

from judge.providers.base import Completion, HealthStatus, LLMProvider, Message
from judge.providers.drift_check import (
    DriftBaseline,
    DriftBaselineStore,
    DriftChecker,
    DriftThresholds,
    levenshtein_distance,
    ngram_cosine_distance,
    normalized_levenshtein,
)
from judge.providers.router import Router


pytestmark = pytest.mark.unit


class _FakeProvider(LLMProvider):
    def __init__(self, *, text: str) -> None:
        self.provider_id = "claude-sonnet-4-6"
        self.model_id = "us.anthropic.claude-sonnet-4-6-v1:0"
        self._text = text

    def complete(self, messages, **kwargs):
        return Completion(
            text=self._text,
            tokens_in=10,
            tokens_out=10,
            cost_usd=0.0,
            finish_reason="stop",
            model_id=self.model_id,
            provider_id=self.provider_id,
            latency_ms=1,
            request_hash="",
        )

    def get_logprobs(self, messages, candidate):
        return None

    def health_check(self) -> HealthStatus:
        return HealthStatus(ok=True, provider_id=self.provider_id, model_id=self.model_id)

    def supports(self, capability: str) -> bool:
        return True


def test_levenshtein_basic():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("abc", "abc") == 0


def test_normalized_levenshtein_bounds():
    assert normalized_levenshtein("", "") == 0.0
    assert 0.0 < normalized_levenshtein("abc", "xyz") <= 1.0


def test_ngram_cosine_distance():
    assert ngram_cosine_distance("hello world", "hello world") == 0.0
    # Different strings should not be 0; should be <= 1.
    d = ngram_cosine_distance("hello world", "goodbye universe")
    assert 0.0 < d <= 1.0


def test_first_probe_records_baseline_no_drift(tmp_path):
    store = DriftBaselineStore(tmp_path)
    checker = DriftChecker(baselines=store, probe_interval_s=0.0)
    provider = _FakeProvider(text="canonical response")
    result = checker.check(
        provider=provider, prompt_id="canonical_v1", prompt="what is 2+2?"
    )
    assert result is not None
    assert result.drifted is False
    # Baseline persisted.
    assert store.get(provider.provider_id, provider.model_id, "canonical_v1") is not None


def test_distance_above_threshold_triggers_alert(tmp_path):
    store = DriftBaselineStore(tmp_path)
    store.put(
        DriftBaseline(
            provider_id="claude-sonnet-4-6",
            model_id="us.anthropic.claude-sonnet-4-6-v1:0",
            prompt_id="canonical_v1",
            prompt="what is 2+2?",
            baseline_response="four and that is final",
            recorded_at=0.0,
        )
    )
    checker = DriftChecker(
        baselines=store,
        probe_interval_s=0.0,
        thresholds=DriftThresholds(levenshtein=0.1, embedding=0.1),
    )
    provider = _FakeProvider(
        text="completely different response, wholly unrelated content here"
    )
    result = checker.check(
        provider=provider, prompt_id="canonical_v1", prompt="what is 2+2?"
    )
    assert result is not None
    assert result.drifted is True
    assert result.distance_levenshtein > 0.1
    # Without router + auto-quarantine flag, no quarantine happens.
    assert result.quarantined is False


def test_auto_quarantine_flips_router_state(tmp_path):
    store = DriftBaselineStore(tmp_path)
    store.put(
        DriftBaseline(
            provider_id="claude-sonnet-4-6",
            model_id="us.anthropic.claude-sonnet-4-6-v1:0",
            prompt_id="canonical_v1",
            prompt="probe",
            baseline_response="original text unchanged",
            recorded_at=0.0,
        )
    )
    provider = _FakeProvider(text="an utterly revised model response")
    router = Router(
        routing_table={"strong_reasoning": ["claude-sonnet-4-6"]},
        providers={"claude-sonnet-4-6": provider},
    )
    checker = DriftChecker(
        baselines=store,
        probe_interval_s=0.0,
        thresholds=DriftThresholds(levenshtein=0.1, embedding=0.1),
        auto_quarantine=True,
    )
    result = checker.check(
        provider=provider,
        prompt_id="canonical_v1",
        prompt="probe",
        router=router,
    )
    assert result is not None
    assert result.drifted is True
    assert result.quarantined is True
    assert router.is_quarantined("claude-sonnet-4-6") is True


def test_probe_not_due_returns_none(tmp_path):
    store = DriftBaselineStore(tmp_path)
    checker = DriftChecker(baselines=store, probe_interval_s=3600.0)
    provider = _FakeProvider(text="r")
    # First call records baseline and updates last_probed_at
    checker.check(provider=provider, prompt_id="canonical_v1", prompt="p")
    # Second call within interval should be a no-op.
    result = checker.check(provider=provider, prompt_id="canonical_v1", prompt="p")
    assert result is None


def test_probe_interval_capped_at_15_minutes(monkeypatch, tmp_path):
    monkeypatch.setenv("DRIFT_PROBE_INTERVAL_SECONDS", "3600")
    store = DriftBaselineStore(tmp_path)
    checker = DriftChecker.from_env(store)
    assert checker.probe_interval_s == 900  # 15 min cap
