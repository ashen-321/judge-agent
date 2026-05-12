"""Build live `LLMProvider` instances from `config/providers.yaml` entries.

Small, stateless helper — not a router. The caller decides whether to
probe the resulting provider, how to keep it, and what to do on error.

Supported `provider:` families in YAML entries:
  * `bedrock_runtime`  — `BedrockRuntimeProvider` (boto3 Converse / InvokeModel)
  * `bedrock_mantle`   — `BedrockMantleProvider` (httpx REST)

Other families (`openai_compatible`, `gemini`, ...) are recognized but
return `None` with a warning log — follow-up work to ship adapters for
them lives in the respective provider modules.
"""
from __future__ import annotations

import logging
import os
from typing import Any

from judge.model_id_resolver import resolve_model_id
from judge.providers.base import Capability, LLMProvider

log = logging.getLogger("judge.provider_factory")


def _capabilities(entry: dict[str, Any]) -> tuple[Capability, ...]:
    raw = entry.get("capabilities") or []
    out: list[Capability] = []
    for cap in raw:
        if cap in ("json_mode", "tools", "logprobs", "long_context"):
            out.append(cap)  # type: ignore[arg-type]
    return tuple(out)


def _build_bedrock_runtime(entry: dict[str, Any]) -> LLMProvider | None:
    try:
        from judge.providers.bedrock_runtime import BedrockRuntimeProvider
    except Exception as exc:  # noqa: BLE001
        log.warning("provider_factory.import_failed family=bedrock_runtime err=%s", exc)
        return None
    region = os.environ.get("JUDGE_MCP_PROVIDER_REGION") or os.environ.get("AWS_REGION")
    if not region:
        log.warning(
            "provider_factory.skip id=%s reason=no_region "
            "(set JUDGE_MCP_PROVIDER_REGION or AWS_REGION)",
            entry.get("id"),
        )
        return None
    return BedrockRuntimeProvider(
        provider_id=str(entry["id"]),
        model_id=resolve_model_id(entry),
        family=str(entry.get("family", "anthropic")),
        capabilities=_capabilities(entry),
        region=region,
    )


def _build_bedrock_mantle(entry: dict[str, Any]) -> LLMProvider | None:
    try:
        from judge.providers.bedrock_mantle import BedrockMantleProvider
    except Exception as exc:  # noqa: BLE001
        log.warning("provider_factory.import_failed family=bedrock_mantle err=%s", exc)
        return None
    if not os.environ.get("BEDROCK_MANTLE_URL"):
        log.warning(
            "provider_factory.skip id=%s reason=no_mantle_url "
            "(set BEDROCK_MANTLE_URL)",
            entry.get("id"),
        )
        return None
    if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        log.warning(
            "provider_factory.skip id=%s reason=no_mantle_token "
            "(set AWS_BEARER_TOKEN_BEDROCK)",
            entry.get("id"),
        )
        return None
    return BedrockMantleProvider(
        provider_id=str(entry["id"]),
        model_id=resolve_model_id(entry),
        capabilities=_capabilities(entry),
    )


_BUILDERS = {
    "bedrock_runtime": _build_bedrock_runtime,
    "bedrock_mantle": _build_bedrock_mantle,
}


def build_provider(entry: dict[str, Any]) -> LLMProvider | None:
    """Instantiate a single `providers.yaml` registry entry.

    Returns `None` (with a warning log) when the family isn't supported
    yet or required credentials are missing. Never raises on missing
    creds — callers may build many entries and tolerate partial coverage.
    """
    family_provider = str(entry.get("provider", "")).strip()
    builder = _BUILDERS.get(family_provider)
    if builder is None:
        log.warning(
            "provider_factory.unsupported id=%s provider=%s",
            entry.get("id"),
            family_provider or "<unset>",
        )
        return None
    try:
        return builder(entry)
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "provider_factory.build_failed id=%s provider=%s err=%s",
            entry.get("id"),
            family_provider,
            exc,
        )
        return None


def build_live_providers(
    registry: list[dict[str, Any]],
) -> dict[str, LLMProvider]:
    """Build every supported entry; skip unbuildable ones. Keyed by `id`."""
    out: dict[str, LLMProvider] = {}
    for entry in registry:
        provider = build_provider(entry)
        if provider is None:
            continue
        out[str(entry["id"])] = provider
    return out
