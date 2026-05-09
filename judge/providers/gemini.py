"""Google Gemini provider via the `google-genai` SDK.

Lazy import so the Python environment does not need `google-genai` installed
for tests or unrelated workflows to run.

Env:
    GOOGLE_API_KEY   — required at .complete() time.
"""
from __future__ import annotations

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


class GeminiProvider(LLMProvider):
    """google-genai Gemini provider for 2.5-pro / 2.5-flash."""

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        api_key: str | None = None,
        capabilities: tuple[Capability, ...] = (),
        cost_per_1m_in: float = 0.0,
        cost_per_1m_out: float = 0.0,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self._api_key = api_key
        self._capabilities = set(capabilities)
        self._cost_in = cost_per_1m_in
        self._cost_out = cost_per_1m_out
        self._client_cache = None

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
        client = self._client()
        start = time.time()
        contents = _messages_to_contents(messages)
        system_instruction = _extract_system(messages)
        try:
            from google.genai import types as genai_types  # noqa: PLC0415
        except ImportError as e:
            raise ProviderError(
                "gemini provider requires `google-genai`; install the "
                "`providers-gemini` optional dependency."
            ) from e
        config = genai_types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_tokens,
            system_instruction=system_instruction or None,
            response_mime_type="application/json" if schema else None,
        )
        try:
            resp = client.models.generate_content(
                model=self.model_id,
                contents=contents,
                config=config,
            )
        except Exception as e:  # noqa: BLE001
            self._raise_for_gemini_error(e)
        latency_ms = int((time.time() - start) * 1000)

        text = getattr(resp, "text", "") or ""
        usage = getattr(resp, "usage_metadata", None)
        tokens_in = getattr(usage, "prompt_token_count", 0) if usage else 0
        tokens_out = getattr(usage, "candidates_token_count", 0) if usage else 0
        finish = "stop"
        candidates = getattr(resp, "candidates", None) or []
        if candidates:
            finish_reason_raw = str(getattr(candidates[0], "finish_reason", "STOP"))
            finish = _map_finish_reason(finish_reason_raw)
        cost = (
            tokens_in * self._cost_in / 1_000_000
            + tokens_out * self._cost_out / 1_000_000
        )
        return Completion(
            text=text,
            tokens_in=int(tokens_in),
            tokens_out=int(tokens_out),
            cost_usd=cost,
            finish_reason=finish,
            model_id=self.model_id,
            provider_id=self.provider_id,
            latency_ms=latency_ms,
            request_hash="",
            tool_calls=[],
            logprobs=None,
            raw_response={"finish_reason": finish},
        )

    def get_logprobs(self, messages: list[Message], candidate: str) -> float | None:
        # Gemini 2.5 series doesn't expose logprobs in the public API.
        return None

    def health_check(self) -> HealthStatus:
        api_key = self._api_key or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            return HealthStatus(
                ok=False,
                provider_id=self.provider_id,
                model_id=self.model_id,
                error="GOOGLE_API_KEY missing",
            )
        return HealthStatus(
            ok=True,
            provider_id=self.provider_id,
            model_id=self.model_id,
        )

    # ---------------------------------------------------------------- internals

    def _client(self):  # noqa: ANN202
        if self._client_cache is not None:
            return self._client_cache
        try:
            from google import genai  # noqa: PLC0415
        except ImportError as e:
            raise ProviderError(
                "gemini provider requires `google-genai`; install the "
                "`providers-gemini` optional dependency."
            ) from e
        api_key = self._api_key or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ProviderError("GOOGLE_API_KEY is not set")
        self._client_cache = genai.Client(api_key=api_key)
        return self._client_cache

    def _raise_for_gemini_error(self, e: Exception) -> None:
        msg = str(e)
        lower = msg.lower()
        if "429" in msg or "resource exhausted" in lower or "rate" in lower:
            raise RateLimitError(msg) from e
        raise ProviderError(msg) from e


def _messages_to_contents(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "user" if m.role == "user" else "model"
        out.append({"role": role, "parts": [{"text": m.content}]})
    return out


def _extract_system(messages: list[Message]) -> str:
    return "\n\n".join(m.content for m in messages if m.role == "system")


def _map_finish_reason(raw: str) -> str:
    s = raw.upper()
    if s in ("STOP", "FINISH_REASON_STOP", "FINISHREASON.STOP"):
        return "stop"
    if s in ("MAX_TOKENS", "FINISH_REASON_MAX_TOKENS"):
        return "length"
    if "TOOL" in s:
        return "tool_use"
    return "stop"
