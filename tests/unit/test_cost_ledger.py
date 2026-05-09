"""Cost ledger unit tests: per-verdict + per-tenant caps, gauges."""
from __future__ import annotations

import pytest

from judge.providers.cost_ledger import (
    BudgetExhausted,
    CostLedger,
    _cost_per_verdict_gauge,
    _tenant_daily_tokens_gauge,
    _tenant_daily_usd_gauge,
    get_ledger,
    reset_ledger_for_tests,
)


pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset():
    reset_ledger_for_tests()
    yield
    reset_ledger_for_tests()


def _open(ledger: CostLedger, *, verdict_id="v1", tenant_id="t", budget=1000) -> None:
    ledger.open_verdict(
        verdict_id=verdict_id,
        tenant_id=tenant_id,
        profile="standard",
        profile_token_budget=budget,
    )


def test_open_and_close_verdict_cycle():
    ledger = CostLedger()
    _open(ledger)
    ledger.record(verdict_id="v1", tenant_id="t", tokens_in=100, tokens_out=50, cost_usd=0.05)
    snapshot = ledger.verdict_usage("v1")
    assert snapshot is not None
    assert snapshot.tokens_in == 100
    assert snapshot.tokens_out == 50
    assert snapshot.cost_usd == 0.05
    closed = ledger.close_verdict("v1", reason="ok")
    assert closed.stopped_reason == "ok"
    assert ledger.verdict_usage("v1") is None


def test_per_verdict_cap_hard_stops():
    ledger = CostLedger()
    ledger.open_verdict(
        verdict_id="v1", tenant_id="t", profile="standard", profile_token_budget=1_000
    )
    # cap = 2 × 1000 = 2000 tokens
    ledger.record(verdict_id="v1", tenant_id="t", tokens_in=1200, tokens_out=500, cost_usd=0.01)
    # Next record pushes past 2000 → BudgetExhausted
    with pytest.raises(BudgetExhausted) as excinfo:
        ledger.record(
            verdict_id="v1", tenant_id="t", tokens_in=500, tokens_out=100, cost_usd=0.01
        )
    assert excinfo.value.scope == "verdict"


def test_per_tenant_token_cap(monkeypatch):
    monkeypatch.setenv("TENANT_t_TOKEN_CAP_DAILY", "500")
    ledger = CostLedger()
    _open(ledger)
    ledger.record(verdict_id="v1", tenant_id="t", tokens_in=200, tokens_out=200, cost_usd=0.01)
    with pytest.raises(BudgetExhausted) as excinfo:
        ledger.record(
            verdict_id="v1", tenant_id="t", tokens_in=200, tokens_out=0, cost_usd=0.001
        )
    assert excinfo.value.scope == "tenant"
    assert excinfo.value.reason == "daily_token_cap"


def test_per_tenant_usd_cap(monkeypatch):
    monkeypatch.setenv("TENANT_t_USD_CAP_DAILY", "0.05")
    ledger = CostLedger()
    _open(ledger)
    ledger.record(verdict_id="v1", tenant_id="t", tokens_in=1, tokens_out=1, cost_usd=0.03)
    with pytest.raises(BudgetExhausted) as excinfo:
        ledger.record(
            verdict_id="v1", tenant_id="t", tokens_in=1, tokens_out=1, cost_usd=0.03
        )
    assert excinfo.value.reason == "daily_usd_cap"


def test_gauges_are_present():
    # Not no-op shim means `labels` returns something non-None.
    assert _cost_per_verdict_gauge is not None
    assert _tenant_daily_usd_gauge is not None
    assert _tenant_daily_tokens_gauge is not None


def test_record_without_open_verdict_logs_but_counts_tenant(caplog):
    ledger = CostLedger()
    # No open_verdict call.
    ledger.record(verdict_id="vx", tenant_id="t", tokens_in=10, tokens_out=10, cost_usd=0.01)
    # Tenant bucket should still reflect the call.
    tokens, usd = ledger.tenant_daily("t")
    assert tokens == 20
    assert usd == 0.01


def test_duplicate_open_raises():
    ledger = CostLedger()
    _open(ledger)
    with pytest.raises(ValueError):
        _open(ledger)


def test_budget_exhausted_does_not_commit_tenant_spend():
    ledger = CostLedger()
    ledger.open_verdict(
        verdict_id="v1", tenant_id="t", profile="standard", profile_token_budget=100
    )
    # First record ok.
    ledger.record(verdict_id="v1", tenant_id="t", tokens_in=150, tokens_out=0, cost_usd=0.01)
    # Next record blown by per-verdict cap (2×100=200; we've used 150; +60 > 200).
    with pytest.raises(BudgetExhausted):
        ledger.record(
            verdict_id="v1", tenant_id="t", tokens_in=60, tokens_out=0, cost_usd=0.005
        )
    # Tenant bucket shows only the allowed spend.
    tokens, usd = ledger.tenant_daily("t")
    assert tokens == 150
    assert abs(usd - 0.01) < 1e-9


def test_drain_events_returns_close_records():
    ledger = CostLedger()
    _open(ledger)
    ledger.record(verdict_id="v1", tenant_id="t", tokens_in=5, tokens_out=5, cost_usd=0.001)
    ledger.close_verdict("v1", reason="done")
    events = ledger.drain_events()
    assert len(events) == 1
    assert events[0]["type"] == "verdict_close"
    assert events[0]["reason"] == "done"


def test_get_ledger_singleton_and_reset():
    a = get_ledger()
    b = get_ledger()
    assert a is b
    reset_ledger_for_tests()
    c = get_ledger()
    assert c is not a
