"""MCP server for judge-agent.

Exposes the judge() pipeline over streamable HTTP so external clients (Claude
Code skills like DOVA, research / web-search MCPs, other agents) can submit
an artifact + profile and receive a signed verdict.

Defaults
--------
* transport : streamable-http (remote-capable)
* host      : 0.0.0.0
* port      : 8085
* path      : /mcp
* auth      : off (bearer-token middleware mounted but no-op unless a token
              is configured — see `JUDGE_MCP_BEARER_TOKEN`)
* metrics   : GET /metrics on the same host/port (Prometheus text format,
              behind the same bearer auth)

Wiring
------
The server invokes a factory returned from the module path in
`--wire` / `JUDGE_MCP_WIRE_PY` (default: `judge.wiring:make_judge_runner`).
Same convention as `JUDGE_CANARY_WIRE_PY` in `scripts/canary_eval.py` so
production wiring can be swapped in without touching this file.

Run
---
    python -m judge.mcp_server --port 8085
    # or via the console script (after `pip install -e .`):
    judge-mcp --port 8085
"""
from __future__ import annotations

import argparse
import hmac
import importlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

log = logging.getLogger("judge.mcp_server")

SERVER_VERSION = "0.1.0"
DEFAULT_WIRE = "judge.wiring:make_judge_runner"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8085
DEFAULT_PATH = "/mcp"


# =============================================================================
# Bearer-token middleware (forward-compatible stub)
# =============================================================================
class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Optional `Authorization: Bearer <token>` gate.

    When `token` is None, every request passes through — this is the
    documented "auth off" mode. When a token is configured, requests without
    a matching header receive 401. Uses `hmac.compare_digest` to avoid timing
    side-channels.

    Future work: swap this for JWT / OAuth2 introspection without touching
    tool handlers.
    """

    def __init__(self, app, token: str | None = None) -> None:
        super().__init__(app)
        self._token = token

    async def dispatch(self, request: Request, call_next):
        if self._token is None:
            return await call_next(request)
        header = request.headers.get("authorization", "")
        prefix = "Bearer "
        if not header.startswith(prefix) or not hmac.compare_digest(
            header[len(prefix) :], self._token
        ):
            return JSONResponse(
                {"error": "unauthorized", "detail": "missing or invalid bearer token"},
                status_code=401,
            )
        return await call_next(request)


# =============================================================================
# Factory loading
# =============================================================================
def _load_runner(wire_spec: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    module_path, _, factory_name = wire_spec.partition(":")
    if not module_path or not factory_name:
        raise ValueError(
            f"invalid --wire spec {wire_spec!r}; expected 'module.path:factory'"
        )
    module = importlib.import_module(module_path)
    factory = getattr(module, factory_name)
    runner = factory()
    if not callable(runner):
        raise TypeError(f"{wire_spec} did not return a callable")
    return runner


# =============================================================================
# MCP instance + tools
# =============================================================================
def _parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _resolve_describe_wiring(wire_spec: str) -> Callable[[], dict[str, Any]] | None:
    """Best-effort lookup of `describe_wiring` on the configured wire module."""
    module_path, _, _ = wire_spec.partition(":")
    if not module_path:
        return None
    try:
        module = importlib.import_module(module_path)
    except Exception:
        return None
    fn = getattr(module, "describe_wiring", None)
    return fn if callable(fn) else None


def build_mcp(
    runner: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    bearer_auth_enabled: bool,
    transport_security: TransportSecuritySettings | None = None,
    describe_wiring: Callable[[], dict[str, Any]] | None = None,
) -> FastMCP:
    kwargs: dict[str, Any] = {}
    if transport_security is not None:
        kwargs["transport_security"] = transport_security
    mcp = FastMCP("judge-agent", **kwargs)

    @mcp.custom_route("/metrics", methods=["GET"])
    async def metrics(request: Request) -> Response:
        """Prometheus exposition of judge.observability.metrics.get_metrics()."""
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        from judge.observability.metrics import get_metrics

        body = generate_latest(get_metrics()._registry)
        return Response(body, media_type=CONTENT_TYPE_LATEST)

    @mcp.tool()
    def judge_evaluate(
        artifact: str | None = None,
        profile: str = "standard_research",
        artifact_type: str = "prose",
        submission_id: str | None = None,
        tenant_id: str = "default",
        adversarial_flag: bool = False,
    ) -> dict[str, Any]:
        """Evaluate an artifact and return a signed verdict.

        Args:
            artifact: raw artifact text (prose, proof, code, plan, analysis).
                **Required** for an actual evaluation. If omitted or empty the
                tool returns a self-describing usage dict instead of erroring —
                MCP clients that probe with `{}` during discovery get a
                helpful response, not a pydantic traceback.
            profile: one of quick_screen | standard_research | engineering |
                math_proof | safety_critical.
            artifact_type: one of prose | proof | code | plan | analysis.
            submission_id: opaque caller-supplied id (auto-generated if None).
            tenant_id: tenant isolation key.
            adversarial_flag: set True if submission is from an adversarial
                source (increases scrutiny).

        Returns:
            Full verdict dict (see `schemas.Verdict`). Key fields:
              - `provenance.verdict_hash`
              - `verdict.label` / `S_lambda` / `interval_S`
              - `abstention.reason` (may be `calibration_missing` on a fresh
                install before a calibration bundle is registered)
              - `axes`
            Or, when called without `artifact`, a usage dict:
              `{"error": "artifact_required", "usage": {...}, "example": {...}}`.
        """
        if artifact is None or not artifact.strip():
            return {
                "error": "artifact_required",
                "message": (
                    "judge_evaluate requires a non-empty `artifact` string. "
                    "Call judge_status() for environment info."
                ),
                "usage": {
                    "artifact": "str (required) — raw artifact text",
                    "profile": "str (default 'standard_research') — "
                    "quick_screen | standard_research | engineering | "
                    "math_proof | safety_critical",
                    "artifact_type": "str (default 'prose') — "
                    "prose | proof | code | plan | analysis",
                    "submission_id": "str | None — auto-generated if omitted",
                    "tenant_id": "str (default 'default')",
                    "adversarial_flag": "bool (default False)",
                },
                "example": {
                    "artifact": "Transformers outperform RNNs on long contexts "
                    "because attention scales better than recurrence.",
                    "profile": "quick_screen",
                },
            }
        result = runner(
            {
                "artifact": artifact,
                "profile": profile,
                "artifact_type": artifact_type,
                "submission_id": submission_id,
                "tenant_id": tenant_id,
                "adversarial_flag": adversarial_flag,
            }
        )
        # Surface wiring status at top level so clients can distinguish a
        # real abstention from a stub-server abstention without parsing
        # abstention.context.
        if describe_wiring is not None:
            try:
                if isinstance(result, dict) and "wiring_status" not in result:
                    result["wiring_status"] = describe_wiring().get("wiring")
            except Exception:
                pass
        return result

    @mcp.tool()
    def judge_replay(
        verdict_hash: str,
        audit_log_path: str | None = None,
    ) -> dict[str, Any]:
        """Hermetic replay of a past verdict.

        Wraps `scripts/replay_verdict.py`. Defaults the audit log path to
        `$AUDIT_LOG_PATH` or `./data/audit_log.jsonl`.
        """
        # Imported lazily so the server can start even if the scripts
        # package is unavailable.
        from scripts.replay_verdict import _find_record, _replay_judge, byte_diff

        path = Path(
            audit_log_path
            or os.environ.get("AUDIT_LOG_PATH", "./data/audit_log.jsonl")
        )
        if not path.exists():
            return {"error": "audit_log_not_found", "path": str(path)}
        record = _find_record(path, verdict_hash)
        if record is None:
            return {"error": "verdict_hash_not_found", "verdict_hash": verdict_hash}
        replay = _replay_judge(record["payload"])
        diff = byte_diff(record["payload"], replay)
        return {"verdict_hash": verdict_hash, **diff}

    @mcp.tool()
    def judge_status() -> dict[str, Any]:
        """Liveness + wiring introspection.

        Clients should call this after connecting to detect a mis-deployed
        server (e.g., `wiring_status == 'thin_reference'` means no real
        calibration is loaded and every verdict will abstain with
        `calibration_missing`).
        """
        info: dict[str, Any] = {
            "server_version": SERVER_VERSION,
            "bearer_auth_enabled": bearer_auth_enabled,
            "calibration_id": os.environ.get("JUDGE_CALIBRATION_ID"),
        }
        # Best-effort wiring introspection — optional on third-party runners.
        if describe_wiring is not None:
            try:
                info.update(describe_wiring())
            except Exception:
                info["wiring"] = "custom"
        else:
            info["wiring"] = "custom"
        return info

    return mcp


# =============================================================================
# CLI
# =============================================================================
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="judge-mcp",
        description="MCP server for judge-agent (streamable HTTP).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("JUDGE_MCP_HOST", DEFAULT_HOST),
        help=f"Bind address (default {DEFAULT_HOST}; env JUDGE_MCP_HOST).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("JUDGE_MCP_PORT", DEFAULT_PORT)),
        help=f"Bind port (default {DEFAULT_PORT}; env JUDGE_MCP_PORT).",
    )
    parser.add_argument(
        "--path",
        default=os.environ.get("JUDGE_MCP_PATH", DEFAULT_PATH),
        help=f"HTTP path for the MCP endpoint (default {DEFAULT_PATH}; env JUDGE_MCP_PATH).",
    )
    parser.add_argument(
        "--bearer-token",
        default=os.environ.get("JUDGE_MCP_BEARER_TOKEN"),
        help="Enable bearer-token auth when set (env JUDGE_MCP_BEARER_TOKEN).",
    )
    parser.add_argument(
        "--wire",
        default=os.environ.get("JUDGE_MCP_WIRE_PY", DEFAULT_WIRE),
        help=f"Runner factory spec module:factory (default {DEFAULT_WIRE}; env JUDGE_MCP_WIRE_PY).",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("JUDGE_MCP_LOG_LEVEL", "info"),
        help="uvicorn log level (debug|info|warning|error).",
    )
    parser.add_argument(
        "--allowed-hosts",
        default=os.environ.get("JUDGE_MCP_ALLOWED_HOSTS"),
        help="Comma-separated Host header allowlist for DNS-rebinding protection "
        "(env JUDGE_MCP_ALLOWED_HOSTS). Example: mcp1.example.com:8085,localhost:8085.",
    )
    parser.add_argument(
        "--allowed-origins",
        default=os.environ.get("JUDGE_MCP_ALLOWED_ORIGINS"),
        help="Comma-separated Origin header allowlist (env JUDGE_MCP_ALLOWED_ORIGINS).",
    )
    parser.add_argument(
        "--require-production-wiring",
        action="store_true",
        default=os.environ.get("JUDGE_MCP_REQUIRE_PRODUCTION_WIRING", "").lower()
        in {"1", "true", "yes"},
        help="Refuse to start if wiring resolves to the thin_reference stub "
        "(env JUDGE_MCP_REQUIRE_PRODUCTION_WIRING).",
    )
    parser.add_argument(
        "--disable-dns-rebinding-protection",
        action="store_true",
        default=os.environ.get("JUDGE_MCP_DISABLE_DNS_REBINDING", "").lower()
        in {"1", "true", "yes"},
        help="Disable Host/Origin header validation (env JUDGE_MCP_DISABLE_DNS_REBINDING). "
        "Only safe behind a trusted reverse proxy.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=args.log_level.upper())

    runner = _load_runner(args.wire)
    bearer_enabled = args.bearer_token is not None

    allowed_hosts = _parse_csv(args.allowed_hosts)
    allowed_origins = _parse_csv(args.allowed_origins)
    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=not args.disable_dns_rebinding_protection,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )

    describe_wiring = _resolve_describe_wiring(args.wire)
    mcp = build_mcp(
        runner,
        bearer_auth_enabled=bearer_enabled,
        transport_security=transport_security,
        describe_wiring=describe_wiring,
    )
    mcp.settings.host = args.host
    mcp.settings.port = args.port
    mcp.settings.streamable_http_path = args.path

    app = mcp.streamable_http_app()
    # Starlette middleware added post-construction (allowed by BaseHTTPMiddleware).
    app.add_middleware(BearerAuthMiddleware, token=args.bearer_token)

    log.info(
        "judge.mcp_server.start host=%s port=%s path=%s wire=%s auth=%s "
        "dns_rebinding_protection=%s allowed_hosts=%s allowed_origins=%s",
        args.host,
        args.port,
        args.path,
        args.wire,
        "on" if bearer_enabled else "off",
        "off" if args.disable_dns_rebinding_protection else "on",
        allowed_hosts or "<localhost-only>",
        allowed_origins or "<localhost-only>",
    )
    if args.host == "0.0.0.0" and not bearer_enabled:  # noqa: S104
        log.warning(
            "mcp_server: binding 0.0.0.0 without bearer auth — pair with "
            "JUDGE_MCP_BEARER_TOKEN or a reverse proxy before exposing remotely."
        )

    # Stub-wiring detection: surface prominently at startup instead of only
    # via judge_status().
    try:
        info = describe_wiring() if describe_wiring is not None else {}
        if info.get("wiring") == "thin_reference":
            msg = (
                "mcp_server: wiring=thin_reference (offline stub). Every "
                "verdict will abstain with calibration_missing and uniform "
                "0.25 label probabilities. Set JUDGE_MCP_WIRE_PY=module:factory "
                "to install production wiring."
            )
            if args.require_production_wiring:
                log.error(msg)
                log.error(
                    "mcp_server: --require-production-wiring is set; refusing to start."
                )
                return 2
            log.warning(msg)
    except Exception:  # pragma: no cover — custom wiring without describe_wiring
        pass

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
