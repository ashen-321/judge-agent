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
