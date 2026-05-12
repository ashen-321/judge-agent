from __future__ import annotations

from typing import Any

import pytest

from judge import model_id_resolver as mir


def test_non_latest_entry_returned_unchanged() -> None:
    entry = {
        "id": "mantle-qwen3-coder",
        "provider": "bedrock_mantle",
        "model_id": "qwen.qwen3-coder-480b-a35b-instruct",
        "family": "qwen",
    }
    assert mir.resolve_model_id(entry) == "qwen.qwen3-coder-480b-a35b-instruct"


def test_version_key_orders_claude_opus_correctly() -> None:
    ids = [
        "anthropic.claude-opus-4-1-20250805-v1:0",
        "anthropic.claude-opus-4-5-20251101-v1:0",
        "anthropic.claude-opus-4-7",
        "anthropic.claude-opus-4-20250514-v1:0",
    ]
    ids.sort(key=mir._version_key, reverse=True)
    assert ids[0] == "anthropic.claude-opus-4-7"


def test_claude_latest_resolves_via_mock_bedrock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = {
        "id": "claude-opus-latest",
        "provider": "bedrock_runtime",
        "model_id": "us.anthropic.claude-opus-4-7-v1:0",
        "family": "anthropic",
    }
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    class _FakeClient:
        def list_foundation_models(self, byProvider: str) -> dict[str, Any]:  # noqa: ARG002
            return {
                "modelSummaries": [
                    {"modelId": "anthropic.claude-opus-4-7"},
                    {"modelId": "anthropic.claude-opus-4-5-20251101-v1:0"},
                    {"modelId": "anthropic.claude-haiku-4-5-20251001-v1:0"},
                    {"modelId": "anthropic.claude-3-opus-20240229-v1:0:28k"},  # throughput suffix dropped
                ]
            }

    class _FakeBoto3:
        @staticmethod
        def client(name: str, region_name: str) -> _FakeClient:  # noqa: ARG004
            return _FakeClient()

    monkeypatch.setitem(__import__("sys").modules, "boto3", _FakeBoto3)

    resolved = mir.resolve_model_id(entry)
    # Should pick opus-4-7 and re-apply the `us.` prefix.
    assert resolved == "us.anthropic.claude-opus-4-7"


def test_claude_latest_fallback_on_api_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = {
        "id": "claude-opus-latest",
        "provider": "bedrock_runtime",
        "model_id": "us.anthropic.claude-opus-4-7-v1:0",
        "family": "anthropic",
    }
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    class _FakeBoto3:
        @staticmethod
        def client(name: str, region_name: str):  # noqa: ARG004
            raise RuntimeError("bedrock unreachable")

    monkeypatch.setitem(__import__("sys").modules, "boto3", _FakeBoto3)

    resolved = mir.resolve_model_id(entry)
    assert resolved == "us.anthropic.claude-opus-4-7-v1:0"  # pinned fallback


def test_mantle_latest_resolves_via_mock_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = {
        "id": "mantle-qwen3-coder-latest",
        "provider": "bedrock_mantle",
        "model_id": "qwen.qwen3-coder-480b-a35b-instruct",
        "family": "qwen",
    }
    monkeypatch.setenv("BEDROCK_MANTLE_URL", "https://mantle.example/v1/chat/completions")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {
                "data": [
                    {"id": "qwen.qwen3-coder-30b-a3b-instruct", "created": 100},
                    {"id": "qwen.qwen3-coder-480b-a35b-instruct-next", "created": 200},
                    {"id": "mistral.ignored", "created": 300},
                ]
            }

    class _FakeHttpx:
        @staticmethod
        def get(url: str, headers: dict[str, str], timeout: float) -> _FakeResp:  # noqa: ARG004
            return _FakeResp()

    monkeypatch.setitem(__import__("sys").modules, "httpx", _FakeHttpx)

    resolved = mir.resolve_model_id(entry)
    assert resolved == "qwen.qwen3-coder-480b-a35b-instruct-next"


def test_mantle_latest_fallback_when_no_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = {
        "id": "mantle-qwen3-coder-latest",
        "provider": "bedrock_mantle",
        "model_id": "qwen.qwen3-coder-480b-a35b-instruct",
        "family": "qwen",
    }
    monkeypatch.setenv("BEDROCK_MANTLE_URL", "https://mantle.example/v1/chat/completions")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {"data": [{"id": "mistral.only", "created": 1}]}

    class _FakeHttpx:
        @staticmethod
        def get(url: str, headers: dict[str, str], timeout: float) -> _FakeResp:  # noqa: ARG004
            return _FakeResp()

    monkeypatch.setitem(__import__("sys").modules, "httpx", _FakeHttpx)

    assert mir.resolve_model_id(entry) == "qwen.qwen3-coder-480b-a35b-instruct"
