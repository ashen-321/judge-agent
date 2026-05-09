"""OpenAI-compatible provider — one class, many endpoints.

Supports OpenAI proper, Anthropic's OpenAI-compat shim, Groq, Together,
Fireworks, local vLLM, etc. The endpoint is selected via env vars:

    OPENAI_COMPAT_<NAME>_BASE_URL   (required)
    OPENAI_COMPAT_<NAME>_API_KEY    (required; literal value)
    OPENAI_COMPAT_<NAME>_MODELS     (comma-separated model ids)
    OPENAI_COMPAT_<NAME>_PRICING    (optional; "in_per_1m:out_per_1m" per model;
                                     "<model_id>=in:out;<model_id2>=in:out")

`register_all_from_env()` scans env and returns one instance per (name, model).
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


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI-compatible HTTP/1.1 chat-completions provider.

    Uses the `openai` Python SDK lazily. If the SDK is missing, `.complete()`
    raises ProviderError with an install hint; construction always succeeds.
    """

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        base_url: str,
        api_key: str,
        capabilities: tuple[Capability, ...] = (),
        cost_per_1m_in: float = 0.0,
        cost_per_1m_out: float = 0.0,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self._base_url = base_url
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
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": m.role, "content": m.content, **({"name": m.name} if m.name else {})}
                for m in messages
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        if tool_registry:
            kwargs["tools"] = tool_registry
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001
            self._raise_for_openai_error(e)
        latency_ms = int((time.time() - start) * 1000)

        choice = resp.choices[0]
        text = choice.message.content or ""
        finish = _map_finish_reason(choice.finish_reason)
        usage = getattr(resp, "usage", None)
        tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
        tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
        tool_calls = [
            {"id": tc.id, "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in (choice.message.tool_calls or [])
        ] if getattr(choice.message, "tool_calls", None) else []
        cost = (
            tokens_in * self._cost_in / 1_000_000
            + tokens_out * self._cost_out / 1_000_000
        )
        return Completion(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            finish_reason=finish,
            model_id=self.model_id,
            provider_id=self.provider_id,
            latency_ms=latency_ms,
            request_hash="",
            tool_calls=tool_calls,
            logprobs=None,
            raw_response={"finish_reason": choice.finish_reason},
        )

    def get_logprobs(self, messages: list[Message], candidate: str) -> float | None:
        # Some endpoints (OpenAI itself) do surface logprobs. This baseline
        # returns None; a subclass can implement a second call with
        # `logprobs=True`, `top_logprobs=...` if the endpoint supports it.
        return None

    def health_check(self) -> HealthStatus:
        if not self._base_url or not self._api_key:
            return HealthStatus(
                ok=False,
                provider_id=self.provider_id,
                model_id=self.model_id,
                error="base_url/api_key missing",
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
            from openai import OpenAI  # noqa: PLC0415
        except ImportError as e:
            raise ProviderError(
                "openai_compatible requires the `openai` SDK. Install "
                "`judge-agent[providers-openai]`."
            ) from e
        self._client_cache = OpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._client_cache

    def _raise_for_openai_error(self, e: Exception) -> None:
        msg = str(e)
        lower = msg.lower()
        if "429" in msg or "rate" in lower or "quota" in lower:
            raise RateLimitError(msg) from e
        raise ProviderError(msg) from e

    # ---------------------------------------------------------------- registry

    @classmethod
    def register_all_from_env(cls) -> list[OpenAICompatibleProvider]:
        """Scan env for OPENAI_COMPAT_* triples; return one instance per model.

        Example:
            OPENAI_COMPAT_OPENAI_BASE_URL=https://api.openai.com/v1
            OPENAI_COMPAT_OPENAI_API_KEY=sk-...
            OPENAI_COMPAT_OPENAI_MODELS=gpt-4o,gpt-4o-mini
            OPENAI_COMPAT_OPENAI_PRICING=gpt-4o=2.50:10.00;gpt-4o-mini=0.15:0.60
        """
        providers: list[OpenAICompatibleProvider] = []
        seen_names: set[str] = set()
        for key in os.environ:
            if not key.startswith("OPENAI_COMPAT_") or not key.endswith("_BASE_URL"):
                continue
            name = key[len("OPENAI_COMPAT_"):-len("_BASE_URL")]
            if name in seen_names:
                continue
            seen_names.add(name)
            base_url = os.environ[key]
            api_key = os.environ.get(f"OPENAI_COMPAT_{name}_API_KEY")
            models_raw = os.environ.get(f"OPENAI_COMPAT_{name}_MODELS", "")
            if not api_key or not models_raw:
                logger.warning(
                    "openai_compatible.incomplete_env",
                    name=name,
                    has_api_key=bool(api_key),
                    has_models=bool(models_raw),
                )
                continue
            pricing = _parse_pricing(os.environ.get(f"OPENAI_COMPAT_{name}_PRICING", ""))
            for model in [m.strip() for m in models_raw.split(",") if m.strip()]:
                in_rate, out_rate = pricing.get(model, (0.0, 0.0))
                providers.append(
                    cls(
                        provider_id=f"openai_compat_{name.lower()}_{model}",
                        model_id=model,
                        base_url=base_url,
                        api_key=api_key,
                        capabilities=("json_mode", "tools"),
                        cost_per_1m_in=in_rate,
                        cost_per_1m_out=out_rate,
                    )
                )
        return providers


def _parse_pricing(raw: str) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    if not raw:
        return out
    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        model, rates = entry.split("=", 1)
        parts = rates.split(":")
        if len(parts) != 2:
            continue
        try:
            out[model.strip()] = (float(parts[0]), float(parts[1]))
        except ValueError:
            continue
    return out


def _map_finish_reason(raw: str) -> str:
    if not raw:
        return "stop"
    s = raw.lower()
    if s == "stop":
        return "stop"
    if s == "length":
        return "length"
    if s in ("tool_calls", "function_call"):
        return "tool_use"
    return "stop"
