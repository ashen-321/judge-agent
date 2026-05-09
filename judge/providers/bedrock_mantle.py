"""Bedrock Mantle provider: REST over httpx.

Calls the Bedrock Mantle chat-completions endpoint (OpenAI-compatible).

Env:
  BEDROCK_MANTLE_URL           — full endpoint URL
                                 (e.g. https://bedrock-mantle.us-west-2.api.aws/v1/chat/completions)
  AWS_BEARER_TOKEN_BEDROCK     — bearer token for authentication

Request body follows OpenAI chat-completions format. Response is translated
to our Completion shape.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import structlog

from judge.providers.base import (
    Capability,
    Completion,
    HealthStatus,
    LLMProvider,
    Message,
    ProviderError,
    RateLimitError,
)

logger = structlog.get_logger(__name__)


class BedrockMantleProvider(LLMProvider):
    """Bedrock Mantle chat-completions REST provider."""

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        endpoint: str | None = None,
        api_key: str | None = None,
        capabilities: tuple[Capability, ...] = (),
        cost_per_1m_in: float = 0.0,
        cost_per_1m_out: float = 0.0,
        timeout_s: float = 30.0,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self._endpoint = endpoint or os.environ.get("BEDROCK_MANTLE_URL")
        self._api_key = api_key or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        self._capabilities = set(capabilities)
        self._cost_in = cost_per_1m_in
        self._cost_out = cost_per_1m_out
        self._timeout = timeout_s

    def supports(self, capability: Capability) -> bool:
        return capability in self._capabilities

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
        return self._complete_raw(
            messages,
            schema=schema,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            tool_registry=tool_registry,
            metadata=metadata,
        )

    def _complete_raw(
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
        if not self._endpoint:
            raise ProviderError(
                "BEDROCK_MANTLE_URL is not set. This provider requires the "
                "Bedrock Mantle endpoint URL to function."
            )
        try:
            import httpx  # noqa: PLC0415
        except ImportError as e:
            raise ProviderError(
                "bedrock_mantle requires httpx; install the base dependency set."
            ) from e
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": m.role, "content": m.content} for m in messages
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": schema}
        if tool_registry:
            body["tools"] = tool_registry

        start = time.time()
        try:
            resp = httpx.post(
                self._endpoint,
                headers=headers,
                content=json.dumps(body),
                timeout=self._timeout,
            )
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"mantle request failed: {e}") from e
        latency_ms = int((time.time() - start) * 1000)

        if resp.status_code == 429:
            raise RateLimitError(f"mantle 429: {resp.text[:200]}")
        if resp.status_code >= 500:
            raise ProviderError(f"mantle {resp.status_code}: {resp.text[:200]}")
        if resp.status_code >= 400:
            raise ProviderError(f"mantle {resp.status_code}: {resp.text[:200]}")

        try:
            payload = resp.json()
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"mantle non-JSON response: {e}") from e

        # Parse OpenAI chat-completions response format
        choices = payload.get("choices", [])
        msg = choices[0]["message"] if choices else {}
        text = msg.get("content") or msg.get("reasoning") or ""
        usage = payload.get("usage", {})
        tokens_in = int(usage.get("prompt_tokens", 0))
        tokens_out = int(usage.get("completion_tokens", 0))
        stop_raw = choices[0].get("finish_reason", "stop") if choices else "stop"
        stop = _map_stop_reason(stop_raw)
        tool_calls = msg.get("tool_calls", []) or []
        cost = (
            tokens_in * self._cost_in / 1_000_000
            + tokens_out * self._cost_out / 1_000_000
        )
        return Completion(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            finish_reason=stop,
            model_id=self.model_id,
            provider_id=self.provider_id,
            latency_ms=latency_ms,
            request_hash="",
            tool_calls=tool_calls,
            logprobs=None,
            raw_response={"finish_reason": stop_raw, "usage": usage},
        )

    def get_logprobs(self, messages: list[Message], candidate: str) -> float | None:
        return None

    def health_check(self) -> HealthStatus:
        if not self._endpoint:
            return HealthStatus(
                ok=False,
                provider_id=self.provider_id,
                model_id=self.model_id,
                error="BEDROCK_MANTLE_URL unset",
            )
        return HealthStatus(
            ok=True,
            provider_id=self.provider_id,
            model_id=self.model_id,
        )


def _map_stop_reason(raw: str) -> str:
    s = (raw or "").lower()
    if s in ("end_turn", "stop", "stop_sequence"):
        return "stop"
    if s == "max_tokens":
        return "length"
    if s in ("tool_use", "tool_use_requested", "tool_calls"):
        return "tool_use"
    return "stop"


# ---------------------------------------------------------------------------
# Registry loader
# ---------------------------------------------------------------------------

def build_from_registry_entry(entry: dict[str, Any]) -> BedrockMantleProvider:
    """Construct a BedrockMantleProvider from a row of config/providers.yaml."""
    caps_raw = entry.get("capabilities", [])
    caps = tuple(c for c in caps_raw if c in {"json_mode", "tools", "logprobs", "long_context"})
    return BedrockMantleProvider(
        provider_id=entry["id"],
        model_id=entry["model_id"],
        capabilities=caps,  # type: ignore[arg-type]
        cost_per_1m_in=float(entry.get("cost_per_1m_in", 0.0)),
        cost_per_1m_out=float(entry.get("cost_per_1m_out", 0.0)),
    )
