"""Resolve `*-latest` provider-registry ids to concrete Bedrock / Mantle
model ids at startup.

Why
---
`providers.yaml` pins conservative defaults (e.g.
`us.anthropic.claude-opus-4-7-v1:0`), but Anthropic + Mantle release new
revisions frequently. Rather than hand-editing `providers.yaml` after every
drop, entries whose `id` ends in `-latest` are resolved dynamically:

* `claude-*-latest`  → `boto3.client("bedrock").list_foundation_models(byProvider="anthropic")`,
  filter by family token (opus / sonnet / haiku), pick the highest-versioned
  id. The prefixes `us.` (cross-region inference profile) and `eu.` / `apac.`
  are preserved if the original `model_id` used one.
* `mantle-*-latest`  → `GET {BEDROCK_MANTLE_URL-without-/chat/completions}/models`,
  filter by family token, pick the entry with the greatest `created`
  timestamp.

On any error (API failure, no match, missing creds) we fall back to the
`model_id` already on the registry entry and log a warning. This keeps the
server startable offline and makes the resolver a pure enhancement.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any

log = logging.getLogger("judge.model_id_resolver")

# Tokens that identify a Claude variant. Order matters — resolver only
# matches the first hit, so more-specific tokens go first.
_CLAUDE_FAMILY_TOKENS = ("opus", "sonnet", "haiku")

# Regex to extract hyphen-separated integer segments from a Claude model
# id. We split small integers (< 1_000_000) into a "semantic version"
# tuple and treat any large integer as a creation datestamp. This keeps
# `claude-opus-4-7` (semver 4.7) ordered ahead of
# `claude-opus-4-5-20251101` (semver 4.5, date 20251101) which is ahead
# of `claude-opus-4-20250514` (semver 4, date 20250514).
_VERSION_NUM_RE = re.compile(r"(\d+(?:-\d+)+)")
_DATESTAMP_MIN = 1_000_000  # 7+ digits → treat as date, not version


def _version_key(model_id: str) -> tuple:
    """Sort key preferring semver tuples over datestamps."""
    semver: list[int] = []
    date_key = 0
    m = _VERSION_NUM_RE.search(model_id)
    if m:
        for chunk in m.group(1).split("-"):
            try:
                n = int(chunk)
            except ValueError:
                continue
            if n >= _DATESTAMP_MIN and date_key == 0:
                date_key = n
                # Any further chunks are discarded — semver ends at the date.
                break
            semver.append(n)
    if date_key == 0:
        # Fallback: scan whole id for a bare 8-digit datestamp.
        date_m = re.search(r"(20\d{6})", model_id)
        if date_m:
            date_key = int(date_m.group(1))
    return (tuple(semver), date_key, model_id)


def _detect_region_prefix(original_model_id: str) -> str:
    for prefix in ("us.", "eu.", "apac."):
        if original_model_id.startswith(prefix):
            return prefix
    return ""


def _resolve_claude_latest(
    family_token: str,
    original_model_id: str,
    region: str | None,
) -> str | None:
    """Return a concrete Claude model id, or None on failure."""
    try:
        import boto3  # noqa: PLC0415
    except ImportError:
        log.warning("model_id_resolver.claude.boto3_missing")
        return None
    region = region or os.environ.get("JUDGE_MCP_PROVIDER_REGION") or os.environ.get(
        "AWS_REGION"
    )
    if not region:
        log.warning("model_id_resolver.claude.no_region")
        return None
    try:
        client = boto3.client("bedrock", region_name=region)
        resp = client.list_foundation_models(byProvider="anthropic")
    except Exception as exc:  # noqa: BLE001
        log.warning("model_id_resolver.claude.list_failed err=%s", exc)
        return None

    prefix = _detect_region_prefix(original_model_id)
    candidates: list[str] = []
    for m in resp.get("modelSummaries", []) or []:
        mid = m.get("modelId") or ""
        lower = mid.lower()
        if family_token not in lower:
            continue
        # Drop throughput suffixes like `:28k`, `:200k` etc.
        if re.search(r":\d+k$", lower):
            continue
        candidates.append(mid)
    if not candidates:
        log.warning(
            "model_id_resolver.claude.no_candidates family=%s", family_token
        )
        return None

    best = max(candidates, key=_version_key)
    # Re-apply the region prefix if the original used one. `list_foundation_models`
    # returns unprefixed foundation-model ids; the caller might need a
    # cross-region inference profile form.
    if prefix and not best.startswith(prefix):
        return prefix + best
    return best


def _resolve_mantle_latest(
    family_token: str,
    original_model_id: str,
) -> str | None:
    base_url = os.environ.get("BEDROCK_MANTLE_URL", "")
    token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    if not base_url or not token:
        log.warning("model_id_resolver.mantle.no_creds")
        return None
    models_url = base_url.rsplit("/", 1)[0] + "/models" if base_url.endswith(
        "/chat/completions"
    ) else base_url.rstrip("/") + "/models"
    try:
        import httpx  # noqa: PLC0415

        resp = httpx.get(
            models_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
    except Exception as exc:  # noqa: BLE001
        log.warning("model_id_resolver.mantle.list_failed err=%s", exc)
        return None

    # Try to match on family token within the id (e.g. "qwen3-coder" matches
    # entries like "qwen.qwen3-coder-480b-...").
    candidates = []
    for entry in data:
        mid = str(entry.get("id", ""))
        if family_token in mid.lower():
            candidates.append((int(entry.get("created", 0)), mid))
    if not candidates:
        log.warning(
            "model_id_resolver.mantle.no_candidates family=%s", family_token
        )
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def resolve_model_id(entry: dict[str, Any]) -> str:
    """Return the concrete `model_id` to use for this registry entry.

    For pinned entries, returns `entry['model_id']` unchanged. For entries
    whose `id` ends in `-latest`, attempts a live lookup; on any failure
    logs a warning and returns the pinned `model_id` from the YAML.
    """
    pinned = str(entry.get("model_id", ""))
    entry_id = str(entry.get("id", ""))
    if not entry_id.endswith("-latest"):
        return pinned

    provider = str(entry.get("provider", ""))
    family = str(entry.get("family", ""))
    region = os.environ.get("JUDGE_MCP_PROVIDER_REGION") or os.environ.get("AWS_REGION")

    # Claude entries live on Bedrock Runtime with family=anthropic.
    # Distinguish opus/sonnet/haiku from the id suffix (`claude-opus-latest`).
    if provider == "bedrock_runtime" and family == "anthropic":
        for token in _CLAUDE_FAMILY_TOKENS:
            if token in entry_id:
                resolved = _resolve_claude_latest(token, pinned, region)
                if resolved and resolved != pinned:
                    log.info(
                        "model_id_resolver.resolved id=%s token=%s %s -> %s",
                        entry_id,
                        token,
                        pinned,
                        resolved,
                    )
                return resolved or pinned
        return pinned

    # Mantle entries. Family token = the id portion after `mantle-`, with
    # `-latest` stripped. For `mantle-qwen3-coder-latest` we'd look for
    # `qwen3-coder` within the Mantle listing.
    if provider == "bedrock_mantle":
        token = entry_id.removeprefix("mantle-").removesuffix("-latest")
        if token:
            resolved = _resolve_mantle_latest(token, pinned)
            if resolved and resolved != pinned:
                log.info(
                    "model_id_resolver.resolved id=%s token=%s %s -> %s",
                    entry_id,
                    token,
                    pinned,
                    resolved,
                )
            return resolved or pinned
        return pinned

    return pinned
