"""Observability: Prometheus metrics, OTel tracing, hash-chained audit log, SLO engine.

All modules degrade gracefully: if `prometheus_client` or `opentelemetry.sdk` are
absent at import time, stubs provide no-op recorders and the tests still run
offline. See docs/DEPLOYMENT.md and docs/runbooks/.
"""
from judge.observability.audit_log import (
    AuditLog,
    AuditLogBackend,
    GENESIS_PREV_HASH,
    JSONLAuditLog,
    S3AuditLog,
    compute_verdict_hash,
)
from judge.observability.metrics import Metrics, get_metrics
from judge.observability.slo import BurnRate, BurnRateWindow, SLOEngine
from judge.observability.tracing import Tracer, get_tracer

__all__ = [
    "AuditLog",
    "AuditLogBackend",
    "BurnRate",
    "BurnRateWindow",
    "GENESIS_PREV_HASH",
    "JSONLAuditLog",
    "Metrics",
    "S3AuditLog",
    "SLOEngine",
    "Tracer",
    "compute_verdict_hash",
    "get_metrics",
    "get_tracer",
]
