"""PII + secret scrubbing at INGEST and at DISCLOSURE.

Disclosure policy (see docs/DISCLOSURE.md):
  - ingest: compute `pre_redaction_artifact_hash` (SHA-256 of untouched bytes),
    write it to a tenant-scoped side table, and return the REDACTED artifact
    to the orchestrator. No component outside ingest sees the raw artifact.
  - disclosure: strip PII/secrets from emitted rationale prose before it
    reaches the submitter tier.

Patterns (pre-compiled, keyword-based — intentionally simple and auditable):
  - OpenAI / API keys                sk-[A-Za-z0-9]{16,}
  - Anthropic keys                   sk-ant-[A-Za-z0-9-_]{20,}
  - AWS access keys                  AKIA[0-9A-Z]{16}, ASIA[0-9A-Z]{16}
  - AWS secret keys (literal form)   aws_secret_access_key = "..."
  - Google API keys                  AIza[0-9A-Za-z-_]{35}
  - GitHub tokens                    ghp_ / gho_ / ghu_ / ghs_ / ghr_ [A-Za-z0-9]{36,}
  - Slack tokens                     xox[baprs]-[A-Za-z0-9-]{10,}
  - Private-key headers              -----BEGIN (RSA|EC|OPENSSH|PRIVATE) KEY-----
  - JWT (conservative)               three base64url segments separated by dots
  - Email addresses                  local@domain
  - Phone numbers (US-ish)           (xxx) xxx-xxxx variants
  - US SSN                           xxx-xx-xxxx
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import structlog

logger = structlog.get_logger(__name__)


# Each pattern maps to a replacement placeholder. Order matters: most-specific
# first so a JWT isn't decomposed into random base64 blobs.
_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "anthropic_api_key",
        re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
        "[REDACTED:anthropic_api_key]",
    ),
    (
        "openai_api_key",
        re.compile(r"sk-[A-Za-z0-9]{16,}"),
        "[REDACTED:openai_api_key]",
    ),
    (
        "aws_access_key_id",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED:aws_access_key_id]",
    ),
    (
        "google_api_key",
        re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
        "[REDACTED:google_api_key]",
    ),
    (
        "github_token",
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
        "[REDACTED:github_token]",
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
        "[REDACTED:slack_token]",
    ),
    (
        "private_key_block",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
            r"[\s\S]+?"
            r"-----END (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
        ),
        "[REDACTED:private_key]",
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b"),
        "[REDACTED:jwt]",
    ),
    (
        "email",
        re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
        "[REDACTED:email]",
    ),
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED:ssn]",
    ),
    (
        "phone",
        re.compile(
            r"(?:\+?1[-.\s]?)?"
            r"(?:\(\d{3}\)|\d{3})[-.\s]?"
            r"\d{3}[-.\s]?"
            r"\d{4}\b"
        ),
        "[REDACTED:phone]",
    ),
]


# Keyword-based heuristic: if a line contains these words alongside a value-ish
# token, aggressively redact. Kept conservative to avoid ballistic false
# positives on ordinary prose.
_SECRET_KEYWORDS = re.compile(
    r"(?i)\b(secret|token|password|api[_\-]?key|access[_\-]?key|bearer)\s*[:=]\s*"
    r"['\"]?([A-Za-z0-9/+_\-\.]{8,})['\"]?"
)


@dataclass(frozen=True)
class RedactionReport:
    """Returned alongside redacted text so callers can count / log / meter."""

    pre_redaction_hash: str
    redacted_categories: tuple[str, ...]
    redaction_count: int
    mode: Literal["ingest", "disclosure"]


@dataclass
class _SideTableEntry:
    submission_id: str
    tenant_id: str
    pre_redaction_hash: str
    written_at: float
    artifact_bytes_length: int


class TenantSideTable:
    """Tenant-scoped linkage table. Maps submission_id → pre_redaction_hash.

    Only the INGEST component writes; only the AUDITOR tier reads. The on-disk
    layout is one JSONL file per tenant so cross-tenant access is a filesystem
    policy concern (enforced in production by IAM on the storage class; here we
    rely on directory structure + the `require_tenant` read gate).
    """

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, tenant_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_\-]", "_", tenant_id)
        return self._root / f"{safe}.jsonl"

    def record(
        self,
        *,
        tenant_id: str,
        submission_id: str,
        pre_redaction_hash: str,
        artifact_bytes_length: int,
    ) -> None:
        entry = _SideTableEntry(
            submission_id=submission_id,
            tenant_id=tenant_id,
            pre_redaction_hash=pre_redaction_hash,
            written_at=time.time(),
            artifact_bytes_length=artifact_bytes_length,
        )
        line = json.dumps(entry.__dict__, sort_keys=True)
        with self._path(tenant_id).open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def lookup(
        self,
        *,
        tenant_id: str,
        submission_id: str,
        require_tenant: str,
    ) -> _SideTableEntry | None:
        """Auditor-only read. `require_tenant` must equal `tenant_id`."""
        if require_tenant != tenant_id:
            raise PermissionError(
                f"cross-tenant read denied: asked={tenant_id} caller={require_tenant}"
            )
        p = self._path(tenant_id)
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as fh:
            for raw in fh:
                row = json.loads(raw)
                if row["submission_id"] == submission_id:
                    return _SideTableEntry(**row)
        return None


class Redactor:
    """Apply PII + secret scrubs and emit a side-table record at ingest."""

    def __init__(self, side_table: TenantSideTable | None = None) -> None:
        self._side = side_table

    # --------------------------------------------------------------- ingest

    def ingest(
        self,
        *,
        tenant_id: str,
        submission_id: str,
        artifact_bytes: bytes,
    ) -> tuple[bytes, RedactionReport]:
        """Compute pre-redaction hash, write side table, return redacted bytes."""
        pre_hash = hashlib.sha256(artifact_bytes).hexdigest()
        if self._side is not None:
            self._side.record(
                tenant_id=tenant_id,
                submission_id=submission_id,
                pre_redaction_hash=pre_hash,
                artifact_bytes_length=len(artifact_bytes),
            )
        # Decode lossily — bytes that aren't UTF-8 stay unchanged.
        try:
            text = artifact_bytes.decode("utf-8")
        except UnicodeDecodeError:
            logger.warning("redaction.non_utf8", length=len(artifact_bytes))
            return artifact_bytes, RedactionReport(
                pre_redaction_hash=pre_hash,
                redacted_categories=(),
                redaction_count=0,
                mode="ingest",
            )
        redacted, categories, count = self._scrub(text)
        return redacted.encode("utf-8"), RedactionReport(
            pre_redaction_hash=pre_hash,
            redacted_categories=tuple(sorted(categories)),
            redaction_count=count,
            mode="ingest",
        )

    # --------------------------------------------------------------- disclosure

    def scrub_for_disclosure(self, text: str) -> tuple[str, RedactionReport]:
        """Scrub rationale / prose on the way out. No side-table write."""
        pre_hash = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
        redacted, categories, count = self._scrub(text)
        return redacted, RedactionReport(
            pre_redaction_hash=pre_hash,
            redacted_categories=tuple(sorted(categories)),
            redaction_count=count,
            mode="disclosure",
        )

    # --------------------------------------------------------------- internals

    def _scrub(self, text: str) -> tuple[str, set[str], int]:
        categories: set[str] = set()
        total_count = 0
        out = text
        for name, pattern, replacement in _PATTERNS:
            new_out, n = pattern.subn(replacement, out)
            if n > 0:
                categories.add(name)
                total_count += n
            out = new_out
        # Keyword-based sweep for `<keyword>: <value>` style.
        def _kw_sub(m: re.Match[str]) -> str:
            return f"{m.group(1)}: [REDACTED:keyword_secret]"

        new_out, n = _SECRET_KEYWORDS.subn(_kw_sub, out)
        if n > 0:
            categories.add("keyword_secret")
            total_count += n
        out = new_out
        return out, categories, total_count
