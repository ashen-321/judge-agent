"""Unit tests for BedrockRuntimeProvider.

Offline invariants:
  - Construction succeeds without boto3 invoked.
  - `supports()` reflects declared capabilities.
  - `_complete_raw` raises ProviderError (helpful message) when boto3 is
    unavailable OR when the underlying Bedrock client errors.
  - Stop-reason mapping is correct.
"""
from __future__ import annotations

import sys
import types
from unittest import mock

import pytest

from judge.providers.base import Message, ProviderError, RateLimitError
from judge.providers.bedrock_runtime import (
    BedrockRuntimeProvider,
    _map_stop_reason,
    build_from_registry_entry,
)


pytestmark = pytest.mark.unit


def _provider(**overrides):
    defaults = dict(
        provider_id="claude-sonnet-4-6",
        model_id="us.anthropic.claude-sonnet-4-6-v1:0",
        family="anthropic",
        capabilities=("json_mode", "tools", "long_context"),
    )
    defaults.update(overrides)
    return BedrockRuntimeProvider(**defaults)


def test_construction_does_not_import_boto3():
    # Fresh provider should not have touched boto3 yet.
    p = _provider()
    assert p._client_cache is None
    assert p.provider_id == "claude-sonnet-4-6"
    assert p.supports("json_mode") is True
    assert p.supports("logprobs") is False


def test_supports_reflects_capabilities():
    p = _provider(capabilities=("json_mode",))
    assert p.supports("json_mode") is True
    assert p.supports("tools") is False


def test_complete_fails_informatively_when_boto3_missing(monkeypatch):
    p = _provider()
    # Force import failure in _client().
    monkeypatch.setitem(sys.modules, "boto3", None)  # None triggers ImportError
    with pytest.raises(ProviderError) as excinfo:
        p.complete([Message(role="user", content="hi")])
    assert "boto3" in str(excinfo.value).lower()


def test_converse_translates_response():
    p = _provider()
    fake_client = mock.MagicMock()
    fake_client.converse.return_value = {
        "output": {
            "message": {
                "content": [
                    {"text": "hello back"},
                ]
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 12, "outputTokens": 4},
    }
    p._client_cache = fake_client
    result = p._complete_raw([Message(role="user", content="hi")])
    assert result.text == "hello back"
    assert result.tokens_in == 12
    assert result.tokens_out == 4
    assert result.finish_reason == "stop"
    assert result.provider_id == "claude-sonnet-4-6"


def test_converse_translates_rate_limit():
    p = _provider()
    fake_client = mock.MagicMock()
    fake_client.converse.side_effect = RuntimeError("ThrottlingException: too many")
    p._client_cache = fake_client
    with pytest.raises(RateLimitError):
        p._complete_raw([Message(role="user", content="hi")])


def test_converse_other_errors_become_provider_error():
    p = _provider()
    fake_client = mock.MagicMock()
    fake_client.converse.side_effect = RuntimeError("ValidationException: bad input")
    p._client_cache = fake_client
    with pytest.raises(ProviderError):
        p._complete_raw([Message(role="user", content="hi")])


def test_stop_reason_mapping():
    assert _map_stop_reason("end_turn") == "stop"
    assert _map_stop_reason("max_tokens") == "length"
    assert _map_stop_reason("tool_use") == "tool_use"
    assert _map_stop_reason("") == "stop"


def test_system_messages_extracted_from_converse():
    p = _provider()
    fake_client = mock.MagicMock()
    fake_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1},
    }
    p._client_cache = fake_client
    messages = [
        Message(role="system", content="be concise"),
        Message(role="user", content="hi"),
    ]
    p._complete_raw(messages)
    call = fake_client.converse.call_args
    assert "system" in call.kwargs
    assert call.kwargs["system"][0]["text"] == "be concise"
    # And user message is in `messages` slot without role=system.
    roles = [m["role"] for m in call.kwargs["messages"]]
    assert roles == ["user"]


def test_build_from_registry_entry_preserves_capabilities():
    entry = {
        "id": "claude-haiku-4-5",
        "model_id": "us.anthropic.claude-haiku-4-5-v1:0",
        "family": "anthropic",
        "capabilities": ["json_mode", "tools"],
        "cost_per_1m_in": 0.8,
        "cost_per_1m_out": 4.0,
    }
    p = build_from_registry_entry(entry)
    assert p.provider_id == "claude-haiku-4-5"
    assert p.supports("json_mode") is True
    assert p.supports("long_context") is False


def test_logprobs_returns_none():
    p = _provider()
    assert p.get_logprobs([], "anything") is None
