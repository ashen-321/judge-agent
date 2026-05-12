from __future__ import annotations

import pytest

from judge.provider_factory import build_live_providers, build_provider


def test_bedrock_runtime_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    entry = {
        "id": "claude-opus-latest",
        "provider": "bedrock_runtime",
        "model_id": "us.anthropic.claude-opus-4-7",
        "family": "anthropic",
        "capabilities": ["json_mode", "long_context"],
    }
    provider = build_provider(entry)
    assert provider is not None
    assert provider.provider_id == "claude-opus-latest"
    assert provider.model_id == "us.anthropic.claude-opus-4-7"


def test_bedrock_runtime_missing_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("JUDGE_MCP_PROVIDER_REGION", raising=False)
    entry = {
        "id": "claude-opus-latest",
        "provider": "bedrock_runtime",
        "model_id": "us.anthropic.claude-opus-4-7",
        "family": "anthropic",
    }
    assert build_provider(entry) is None


def test_bedrock_mantle_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEDROCK_MANTLE_URL", "https://mantle.example/v1/chat/completions")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    entry = {
        "id": "mantle-qwen3-coder",
        "provider": "bedrock_mantle",
        "model_id": "qwen.qwen3-coder-480b-a35b-instruct",
        "family": "qwen",
        "capabilities": ["json_mode"],
    }
    provider = build_provider(entry)
    assert provider is not None
    assert provider.provider_id == "mantle-qwen3-coder"


def test_bedrock_mantle_missing_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEDROCK_MANTLE_URL", "https://mantle.example/v1/chat/completions")
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    entry = {
        "id": "mantle-qwen3-coder",
        "provider": "bedrock_mantle",
        "model_id": "qwen.qwen3-coder-480b-a35b-instruct",
        "family": "qwen",
    }
    assert build_provider(entry) is None


def test_unsupported_family_returns_none(caplog) -> None:
    entry = {"id": "gemini-3-pro", "provider": "gemini", "model_id": "gemini-3-pro"}
    with caplog.at_level("WARNING"):
        assert build_provider(entry) is None
    assert any("unsupported" in r.message for r in caplog.records)


def test_build_live_providers_skips_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.delenv("BEDROCK_MANTLE_URL", raising=False)
    registry = [
        {"id": "ok", "provider": "bedrock_runtime", "model_id": "m", "family": "anthropic"},
        {"id": "skip_mantle", "provider": "bedrock_mantle", "model_id": "x", "family": "qwen"},
        {"id": "skip_unknown", "provider": "gemini", "model_id": "g"},
    ]
    live = build_live_providers(registry)
    assert set(live.keys()) == {"ok"}
