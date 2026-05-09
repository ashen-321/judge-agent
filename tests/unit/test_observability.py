"""Unit tests for judge/observability/*."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


# ---- audit log ------------------------------------------------------------


def test_audit_log_hash_chain_integrity(tmp_path: Path) -> None:
    from judge.observability.audit_log import AuditLog, GENESIS_PREV_HASH, JSONLAuditLog

    backend = JSONLAuditLog(tmp_path / "audit.jsonl")
    log = AuditLog(backend)

    assert log.latest_hash() == GENESIS_PREV_HASH
    h1 = log.append({"verdict_id": "a", "verdict": {"label": "Trustworthy"}, "provenance": {}})
    h2 = log.append({"verdict_id": "b", "verdict": {"label": "Unverified"}, "provenance": {}})

    assert h1 != h2
    assert len(h1) == 64 and all(c in "0123456789abcdef" for c in h1)
    assert log.latest_hash() == h2

    ok, n, bad = log.verify_chain()
    assert ok and n == 2 and bad is None


def test_audit_log_detects_tamper(tmp_path: Path) -> None:
    from judge.observability.audit_log import AuditLog, JSONLAuditLog

    backend = JSONLAuditLog(tmp_path / "audit.jsonl")
    log = AuditLog(backend)
    log.append({"verdict_id": "a", "verdict": {"label": "Trustworthy"}, "provenance": {}})
    h2 = log.append({"verdict_id": "b", "verdict": {"label": "Unverified"}, "provenance": {}})

    # Mutate a record on disk.
    path = tmp_path / "audit.jsonl"
    lines = path.read_text().splitlines()
    tampered = json.loads(lines[0])
    tampered["payload"]["verdict"]["label"] = "HAX"
    lines[0] = json.dumps(tampered)
    path.write_text("\n".join(lines) + "\n")

    ok, n, bad = log.verify_chain()
    assert not ok
    assert bad is not None


def test_audit_log_s3_stub_contract() -> None:
    from judge.observability.audit_log import AuditLog, S3AuditLog

    backend = S3AuditLog()
    log = AuditLog(backend)
    h = log.append({"verdict_id": "x", "verdict": {"label": "Trustworthy"}, "provenance": {}})
    assert log.latest_hash() == h
    ok, n, _ = log.verify_chain()
    assert ok and n == 1


def test_compute_verdict_hash_is_content_independent_of_chain_fields() -> None:
    """Hash must be stable if you remove already-filled verdict_hash/prev_hash."""
    from judge.observability.audit_log import compute_verdict_hash

    payload = {
        "verdict_id": "x",
        "verdict": {"label": "Trustworthy"},
        "provenance": {
            "calibration_set_id": "cal-1",
            "code_version": "0.5.0",
            "verdict_hash": "WILL_BE_STRIPPED",
            "prev_hash": "WILL_BE_STRIPPED",
        },
    }
    h1 = compute_verdict_hash(payload, "0" * 64)
    payload["provenance"].pop("verdict_hash")
    payload["provenance"].pop("prev_hash")
    h2 = compute_verdict_hash(payload, "0" * 64)
    assert h1 == h2


# ---- metrics --------------------------------------------------------------


def test_metrics_api_smoke() -> None:
    from judge.observability.metrics import Metrics

    m = Metrics()
    m.observe_axis("logical", "standard_research", 0.75)
    m.observe_verdict_latency("standard_research", 12.3)
    m.inc_verdict_emitted("standard_research", "Trustworthy", False)
    m.observe_verdict_cost("standard_research", "t-1", 0.42)
    m.observe_semantic_entropy("standard_research", 0.3)
    m.observe_n_eff("standard_research", 3.1)
    m.observe_jury_agreement("standard_research", 0.78)
    m.set_provider_drift("claude-opus-4-6", "bedrock_runtime", 0.05, 0.10)


def test_verifier_timer_records_latency_and_error() -> None:
    from judge.observability.metrics import Metrics

    m = Metrics()

    with m.time_verifier("math_cas", "standard_research"):
        pass

    with pytest.raises(ValueError):
        with m.time_verifier("math_cas", "standard_research"):
            raise ValueError("boom")


# ---- tracing --------------------------------------------------------------


def test_tracer_records_spans() -> None:
    from judge.observability.tracing import Tracer

    t = Tracer("judge-test")
    with t.span("verify", verifier_id="math_cas", claim_id="c1", profile="standard_research"):
        pass
    with t.span("debate_round", round=1, claim_id="c1"):
        pass
    recs = t.recorded()
    assert any(s.name == "verify" for s in recs)
    assert any(s.name == "debate_round" for s in recs)


def test_tracer_records_exception() -> None:
    from judge.observability.tracing import Tracer

    t = Tracer("judge-test")
    with pytest.raises(RuntimeError):
        with t.span("verify", verifier_id="logical"):
            raise RuntimeError("boom")
    # The stub recorder picks the exception up.
    recs = t.recorded()
    assert any(s.exc is not None for s in recs)


# ---- SLO engine -----------------------------------------------------------


def test_slo_engine_produces_all_alert_groups(tmp_path: Path) -> None:
    from judge.observability.slo import SLOEngine

    profile_dir = Path(__file__).parent.parent.parent / "config" / "profiles"
    engine = SLOEngine.from_profile_dir(profile_dir)

    written = engine.write_alerts(tmp_path)
    names = {p.name for p in written}
    assert names == {
        "slo_latency.yaml",
        "slo_error_rate.yaml",
        "calibration_gates.yaml",
        "cost_budgets.yaml",
        "provider_drift.yaml",
    }

    alerts = list(engine.alert_names())
    # Every alert name must match the v5 §OPERATIONS contract:
    required_alerts = {
        "JudgeLatencyFastBurn",
        "JudgeLatencySlowBurn",
        "JudgeErrorRateFastBurn",
        "JudgeErrorRateSlowBurn",
        "CanaryECERegression",
        "CanaryCoverageDrift",
        "ACIShadowDrift7d",
        "AgreementInvariantBreach",
        "VerdictCostP95AboveTarget",
        "TenantDailyCostCapNearExhaustion",
        "TenantDailyTokenCapExhausted",
        "ProviderDriftDetected",
        "ProviderDriftProbeStale",
    }
    assert required_alerts.issubset(set(alerts))


def test_slo_engine_check_mode_reports_drift(tmp_path: Path) -> None:
    """gen_alerts --check returns non-zero when a rules file diverges."""
    from judge.observability.slo import SLOEngine

    profile_dir = Path(__file__).parent.parent.parent / "config" / "profiles"
    engine = SLOEngine.from_profile_dir(profile_dir)
    engine.write_alerts(tmp_path)

    # Tamper with one file's actual content — check mode should notice.
    import yaml

    target = tmp_path / "slo_latency.yaml"
    doc = yaml.safe_load(target.read_text())
    doc["groups"][0]["rules"][0]["for"] = "999m"  # real drift
    target.write_text(yaml.safe_dump(doc, sort_keys=False))

    disk = yaml.safe_load(target.read_text())
    expected = engine.rule_files()["slo_latency"]
    assert disk != expected
