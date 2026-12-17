"""BearerAuthMiddleware — 401 when a token is configured but request lacks /
mismatches; pass-through when no token is configured."""
from __future__ import annotations

from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from judge.mcp_server import BearerAuthMiddleware


def _app(token: str | None) -> Starlette:
    async def ok(request):  # noqa: ANN001
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/", ok)])
    app.add_middleware(BearerAuthMiddleware, token=token)
    return app


def test_passthrough_when_no_token():
    client = TestClient(_app(None))
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.text == "ok"


def test_rejects_missing_header():
    client = TestClient(_app("s3cret"))
    resp = client.get("/")
    assert resp.status_code == 401
    assert resp.json()["error"] == "unauthorized"


def test_rejects_wrong_token():
    client = TestClient(_app("s3cret"))
    resp = client.get("/", headers={"Authorization": "Bearer nope"})
    assert resp.status_code == 401


def test_rejects_non_bearer_scheme():
    client = TestClient(_app("s3cret"))
    resp = client.get("/", headers={"Authorization": "Basic s3cret"})
    assert resp.status_code == 401


def test_accepts_correct_token():
    client = TestClient(_app("s3cret"))
    resp = client.get("/", headers={"Authorization": "Bearer s3cret"})
    assert resp.status_code == 200
    assert resp.text == "ok"


def _metrics_app(token: str | None):
    from judge.mcp_server import build_mcp

    mcp = build_mcp(lambda req: {}, bearer_auth_enabled=token is not None)
    app = mcp.streamable_http_app()
    app.add_middleware(BearerAuthMiddleware, token=token)
    return app


def test_metrics_route_serves_prometheus_text():
    resp = TestClient(_metrics_app(None)).get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert "judge_verdict_latency_seconds" in resp.text


def test_metrics_route_respects_bearer_auth():
    client = TestClient(_metrics_app("s3cret"))
    assert client.get("/metrics").status_code == 401
    ok = client.get("/metrics", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
