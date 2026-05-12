"""Bedrock Runtime provider (boto3 bedrock-runtime).

Models supported: Claude Opus/Sonnet/Haiku 4-x, Amazon Nova Pro/Lite/Micro,
Meta Llama 3.3, Mistral Large 2. Both Converse API (preferred) and legacy
InvokeModel (fallback for families without Converse support) paths.

Lazy boto3 import: `import boto3` happens inside `_client()` so tests pass
without the SDK installed. On a `.complete()` call with boto3 missing, we
raise `ProviderError` with a helpful install hint.

Capabilities advertised per family are sourced from `config/providers.yaml`
and passed in at construction; the provider does NOT introspect registry
state — it's given what it needs.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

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


# Which invocation path a given model uses. Claude + Nova + Mistral + Llama
# all support the Converse API on Bedrock; the map is here mainly so it can
# be overridden in tests.
_INVOKE_PATHS: dict[str, Literal["converse", "invoke_model"]] = {
    "anthropic": "converse",
    "amazon": "converse",
    "meta": "converse",
    "mistral": "converse",
}


@dataclass
class _Pricing:
    cost_per_1m_in: float
    cost_per_1m_out: float

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (
            tokens_in * self.cost_per_1m_in / 1_000_000
            + tokens_out * self.cost_per_1m_out / 1_000_000
        )


class BedrockRuntimeProvider(LLMProvider):
    """boto3 bedrock-runtime provider wrapping Converse + InvokeModel."""

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        family: str,
        capabilities: tuple[Capability, ...] = (),
        pricing: _Pricing | None = None,
        region: str | None = None,
        invoke_path: Literal["converse", "invoke_model", "auto"] = "auto",
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self._family = family
        self._capabilities = set(capabilities)
        self._pricing = pricing or _Pricing(0.0, 0.0)
        self._region = region or os.environ.get("AWS_REGION", "us-east-1")
        self._path: Literal["converse", "invoke_model"] = (
            _INVOKE_PATHS.get(family, "converse") if invoke_path == "auto" else invoke_path
        )
        self._client_cache = None  # lazy
        # Flipped true after the first ValidationException about deprecated
        # `temperature` / `topP` (e.g. claude-opus-4-7). Sticky — once the
        # model has rejected them we don't send them again for this provider.
        self._drop_sampling_params = False

    # ---------------------------------------------------------------- capabilities

    def supports(self, capability: Capability) -> bool:
        return capability in self._capabilities

    # ---------------------------------------------------------------- complete

    def complete(
        self,
        messages: list[Message],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float | None = 0.0,
        top_p: float | None = 1.0,
        max_tokens: int = 4096,
        tool_registry: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Completion:
        """Public entry. MUST flow through response_cache wrapper in production.

        We leave this method callable for tests that explicitly bypass the
        cache — but the canonical path is `CachedProvider.complete()` which
        delegates here via `_complete_raw()`.
        """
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
        temperature: float | None = 0.0,
        top_p: float | None = 1.0,
        max_tokens: int = 4096,
        tool_registry: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Completion:
        client = self._client()
        start = time.time()

        # Some newer Anthropic models on Bedrock (e.g. claude-opus-4-7)
        # reject `temperature` / `topP`. We retry once without them on a
        # "deprecated" ValidationException and remember the verdict.
        effective_temp = None if self._drop_sampling_params else temperature
        effective_top_p = None if self._drop_sampling_params else top_p

        def _call(temp, tp):
            if self._path == "converse":
                return self._converse(
                    client,
                    messages,
                    temperature=temp,
                    top_p=tp,
                    max_tokens=max_tokens,
                    tool_registry=tool_registry,
                )
            return self._invoke_model(
                client,
                messages,
                temperature=temp,
                top_p=tp,
                max_tokens=max_tokens,
                schema=schema,
            )

        try:
            text, tokens_in, tokens_out, stop_reason, raw = _call(
                effective_temp, effective_top_p
            )
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if (
                not self._drop_sampling_params
                and "deprecated" in msg
                and ("temperature" in msg or "topP" in msg or "top_p" in msg)
            ):
                self._drop_sampling_params = True
                try:
                    text, tokens_in, tokens_out, stop_reason, raw = _call(None, None)
                except Exception as e2:  # noqa: BLE001
                    self._raise_for_bedrock_error(e2)
            else:
                self._raise_for_bedrock_error(e)
        latency_ms = int((time.time() - start) * 1000)
        return Completion(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=self._pricing.cost(tokens_in, tokens_out),
            finish_reason=stop_reason,
            model_id=self.model_id,
            provider_id=self.provider_id,
            latency_ms=latency_ms,
            request_hash="",  # filled by the cache wrapper
            tool_calls=raw.get("tool_calls", []),
            logprobs=None,
            raw_response=raw,
        )

    # ---------------------------------------------------------------- logprobs

    def get_logprobs(self, messages: list[Message], candidate: str) -> float | None:
        # Bedrock Converse does not expose per-token logprobs today. Verbalized
        # confidence only. Return None so the router knows to skip logprob routing.
        return None

    # ---------------------------------------------------------------- health

    def health_check(self) -> HealthStatus:
        try:
            _ = self._client()
            return HealthStatus(
                ok=True,
                provider_id=self.provider_id,
                model_id=self.model_id,
            )
        except ProviderError as e:
            return HealthStatus(
                ok=False,
                provider_id=self.provider_id,
                model_id=self.model_id,
                error=str(e),
            )

    # ---------------------------------------------------------------- internals

    def _client(self):  # noqa: ANN202
        if self._client_cache is not None:
            return self._client_cache
        try:
            import boto3  # noqa: PLC0415
        except ImportError as e:
            raise ProviderError(
                "bedrock_runtime requires boto3; add it to your environment "
                "or install the base dependency set."
            ) from e
        self._client_cache = boto3.client("bedrock-runtime", region_name=self._region)
        return self._client_cache

    def _raise_for_bedrock_error(self, e: Exception) -> None:
        """Translate botocore exceptions to our error types. Never returns."""
        msg = str(e)
        lower = msg.lower()
        if "throttl" in lower or "toomanyrequests" in lower or "rate" in lower:
            raise RateLimitError(msg) from e
        raise ProviderError(msg) from e

    # --------- Converse path ---------

    def _converse(
        self,
        client,  # noqa: ANN001
        messages: list[Message],
        *,
        temperature: float | None,
        top_p: float | None,
        max_tokens: int,
        tool_registry: list[dict[str, Any]] | None,
    ) -> tuple[str, int, int, str, dict[str, Any]]:
        conv_messages: list[dict[str, Any]] = []
        system_blocks: list[dict[str, str]] = []
        for m in messages:
            if m.role == "system":
                system_blocks.append({"text": m.content})
                continue
            conv_messages.append(
                {"role": m.role, "content": [{"text": m.content}]}
            )
        inference_config: dict[str, Any] = {"maxTokens": max_tokens}
        if temperature is not None:
            inference_config["temperature"] = temperature
        if top_p is not None:
            inference_config["topP"] = top_p
        kwargs: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": conv_messages,
            "inferenceConfig": inference_config,
        }
        if system_blocks:
            kwargs["system"] = system_blocks
        if tool_registry:
            kwargs["toolConfig"] = {"tools": tool_registry}
        resp = client.converse(**kwargs)
        output = resp.get("output", {}).get("message", {})
        parts = output.get("content", [])
        text = "".join(p.get("text", "") for p in parts if "text" in p)
        tool_calls = [
            p["toolUse"]
            for p in parts
            if "toolUse" in p
        ]
        usage = resp.get("usage", {})
        tokens_in = int(usage.get("inputTokens", 0))
        tokens_out = int(usage.get("outputTokens", 0))
        stop_reason_raw = resp.get("stopReason", "end_turn")
        stop_reason = _map_stop_reason(stop_reason_raw)
        raw = {
            "stopReason": stop_reason_raw,
            "usage": usage,
            "tool_calls": tool_calls,
        }
        return text, tokens_in, tokens_out, stop_reason, raw

    # --------- InvokeModel path (legacy) ---------

    def _invoke_model(
        self,
        client,  # noqa: ANN001
        messages: list[Message],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        schema: dict[str, Any] | None,
    ) -> tuple[str, int, int, str, dict[str, Any]]:
        # Body shape varies by family. We implement the Anthropic messages
        # body as the canonical legacy form; other families use Converse above.
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "messages": [
                {"role": m.role, "content": [{"type": "text", "text": m.content}]}
                for m in messages
                if m.role != "system"
            ],
        }
        system_text = "\n\n".join(m.content for m in messages if m.role == "system")
        if system_text:
            body["system"] = system_text
        resp = client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body).encode("utf-8"),
        )
        payload = json.loads(resp["body"].read())
        parts = payload.get("content", [])
        text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
        tokens_in = int(payload.get("usage", {}).get("input_tokens", 0))
        tokens_out = int(payload.get("usage", {}).get("output_tokens", 0))
        stop_reason = _map_stop_reason(payload.get("stop_reason", "end_turn"))
        raw = {
            "stop_reason": payload.get("stop_reason"),
            "usage": payload.get("usage", {}),
            "tool_calls": [],
        }
        return text, tokens_in, tokens_out, stop_reason, raw


def _map_stop_reason(raw: str) -> str:
    """Map Bedrock / Anthropic stop reasons into our Completion enum values."""
    s = (raw or "").lower()
    if s in ("end_turn", "stop_sequence", "stop"):
        return "stop"
    if s == "max_tokens":
        return "length"
    if s in ("tool_use", "tool_use_requested"):
        return "tool_use"
    return "stop"


# ---------------------------------------------------------------------------
# Registry loader
# ---------------------------------------------------------------------------

def build_from_registry_entry(entry: dict[str, Any]) -> BedrockRuntimeProvider:
    """Construct a BedrockRuntimeProvider from a row of config/providers.yaml."""
    pricing = _Pricing(
        cost_per_1m_in=float(entry.get("cost_per_1m_in", 0.0)),
        cost_per_1m_out=float(entry.get("cost_per_1m_out", 0.0)),
    )
    caps_raw = entry.get("capabilities", [])
    caps = tuple(c for c in caps_raw if c in {"json_mode", "tools", "logprobs", "long_context"})
    return BedrockRuntimeProvider(
        provider_id=entry["id"],
        model_id=entry["model_id"],
        family=entry.get("family", "unknown"),
        capabilities=caps,  # type: ignore[arg-type]
        pricing=pricing,
    )
