"""Router tests: fallback chain, quarantine, circuit breaker."""
from __future__ import annotations

from unittest import mock

import pytest

from judge.providers.base import (
    Completion,
    HealthStatus,
    LLMProvider,
    Message,
    ProviderError,
    RateLimitError,
)
from judge.providers.router import Router, RouterError


pytestmark = pytest.mark.unit


class _FakeProvider(LLMProvider):
    def __init__(self, provider_id: str, *, behaviour: list[str]) -> None:
        self.provider_id = provider_id
        self.model_id = f"model-{provider_id}"
        self._behaviour = list(behaviour)
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        if not self._behaviour:
            b = "ok"
        else:
            b = self._behaviour.pop(0)
        if b == "rate_limit":
            raise RateLimitError("throttled")
        if b == "error":
            raise ProviderError("5xx")
        return Completion(
            text=f"ok-{self.provider_id}",
            tokens_in=1,
            tokens_out=1,
            cost_usd=0.0,
            finish_reason="stop",
            model_id=self.model_id,
            provider_id=self.provider_id,
            latency_ms=1,
            request_hash="",
        )

    def get_logprobs(self, messages, candidate):
        return None

    def health_check(self) -> HealthStatus:
        return HealthStatus(ok=True, provider_id=self.provider_id, model_id=self.model_id)

    def supports(self, capability: str) -> bool:
        return True


def _router(chain: list[str], providers: dict[str, LLMProvider]) -> Router:
    return Router(
        routing_table={"strong_reasoning": chain},
        providers=providers,
        breaker_threshold=3,
    )


def test_rotates_on_rate_limit():
    p1 = _FakeProvider("claude-opus", behaviour=["rate_limit"])
    p2 = _FakeProvider("gemini-pro", behaviour=["ok"])
    r = _router(["claude-opus", "gemini-pro"], {"claude-opus": p1, "gemini-pro": p2})
    c = r.call(
        "strong_reasoning",
        complete_kwargs={
            "messages": [Message(role="user", content="hi")],
        },
    )
    assert c.provider_id == "gemini-pro"
    assert p1.calls == 1
    assert p2.calls == 1


def test_rotates_on_provider_error():
    p1 = _FakeProvider("claude-opus", behaviour=["error"])
    p2 = _FakeProvider("gemini-pro", behaviour=["ok"])
    r = _router(["claude-opus", "gemini-pro"], {"claude-opus": p1, "gemini-pro": p2})
    r.call(
        "strong_reasoning",
        complete_kwargs={"messages": [Message(role="user", content="x")]},
    )
    assert p2.calls == 1


def test_all_fail_raises_router_error():
    p1 = _FakeProvider("claude-opus", behaviour=["error"])
    p2 = _FakeProvider("gemini-pro", behaviour=["rate_limit"])
    r = _router(["claude-opus", "gemini-pro"], {"claude-opus": p1, "gemini-pro": p2})
    with pytest.raises(RouterError):
        r.call(
            "strong_reasoning",
            complete_kwargs={"messages": [Message(role="user", content="x")]},
        )


def test_quarantined_providers_are_skipped():
    p1 = _FakeProvider("claude-opus", behaviour=["ok"])
    p2 = _FakeProvider("gemini-pro", behaviour=["ok"])
    r = _router(["claude-opus", "gemini-pro"], {"claude-opus": p1, "gemini-pro": p2})
    r.quarantine("claude-opus", reason="drift")
    c = r.call(
        "strong_reasoning",
        complete_kwargs={"messages": [Message(role="user", content="x")]},
    )
    assert c.provider_id == "gemini-pro"
    assert p1.calls == 0
    # Unquarantine restores it.
    r.unquarantine("claude-opus")
    assert r.route("strong_reasoning")[0].provider_id == "claude-opus"


def test_circuit_breaker_opens_after_threshold():
    p1 = _FakeProvider("claude-opus", behaviour=["error", "error", "error"])
    p2 = _FakeProvider("gemini-pro", behaviour=["ok", "ok", "ok", "ok"])
    r = _router(["claude-opus", "gemini-pro"], {"claude-opus": p1, "gemini-pro": p2})
    r.breaker_cooldown_s = 30.0
    # Three successive failures on p1 trip the breaker.
    for _ in range(3):
        r.call(
            "strong_reasoning",
            complete_kwargs={"messages": [Message(role="user", content="x")]},
        )
    # Breaker open: live list skips p1.
    live = r.route("strong_reasoning")
    assert [p.provider_id for p in live] == ["gemini-pro"]


def test_unknown_capability_class_errors():
    r = Router(routing_table={"strong_reasoning": []}, providers={})
    with pytest.raises(RouterError):
        r.route("not_a_class")


def test_missing_provider_is_skipped():
    p2 = _FakeProvider("gemini-pro", behaviour=["ok"])
    r = _router(["missing-one", "gemini-pro"], {"gemini-pro": p2})
    c = r.call(
        "strong_reasoning",
        complete_kwargs={"messages": [Message(role="user", content="x")]},
    )
    assert c.provider_id == "gemini-pro"


def test_from_config_loads_routing_table(tmp_path):
    yaml_path = tmp_path / "providers.yaml"
    yaml_path.write_text(
        """
routing:
  strong_reasoning:
    - alpha
    - beta
  fast_cheap: [gamma]
  schema_extraction: [alpha]
  debate_adversary_a: [alpha]
  debate_adversary_b: [beta]
  long_context: [alpha]
""",
        encoding="utf-8",
    )
    r = Router.from_config(yaml_path, providers={})
    assert r.routing_table["strong_reasoning"] == ["alpha", "beta"]
    assert r.routing_table["fast_cheap"] == ["gamma"]
