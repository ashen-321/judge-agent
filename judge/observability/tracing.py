"""OpenTelemetry tracing: span per verifier + per debate round.

Span attributes we attach (consistent across the codebase):
  verifier_id, claim_id, trace_id, profile, tenant_id, verdict_id, calibration_set_id

Degrades to a no-op stub if opentelemetry.sdk is unavailable; the stub records
spans in-memory so unit tests can assert we created them.
"""
from __future__ import annotations

import contextlib
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator

try:  # pragma: no cover
    from opentelemetry import trace as _ot_trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    _OTEL_AVAILABLE = True
except Exception:  # pragma: no cover
    _OTEL_AVAILABLE = False
    _ot_trace = None
    Resource = TracerProvider = BatchSpanProcessor = None  # type: ignore


# ---- Stub span recorder ----------------------------------------------------


@dataclass
class _StubSpan:
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    started_at: float = 0.0
    ended_at: float | None = None
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    status: str = "unset"
    exc: BaseException | None = None
    children: list[_StubSpan] = field(default_factory=list)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append((name, attributes or {}))

    def set_status(self, status: str) -> None:
        self.status = status

    def record_exception(self, exc: BaseException) -> None:
        self.exc = exc
        self.status = "error"


class Tracer:
    """Uniform tracer surface for judge verifiers, debate rounds, scripts.

    Use `span(name, **attrs)` as a context manager.  Attributes defined in
    the public contract above are applied automatically if passed as kwargs.
    """

    def __init__(self, service_name: str = "judge-agent") -> None:
        self._service = service_name
        self._lock = threading.Lock()
        self._spans: list[_StubSpan] = []
        self._tracer: Any = None
        if _OTEL_AVAILABLE:
            provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
            _ot_trace.set_tracer_provider(provider)
            self._tracer = _ot_trace.get_tracer(service_name)

    @contextlib.contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[_StubSpan]:
        """Open a span; attributes are flushed on enter and on error."""
        trace_id = attrs.get("trace_id") or str(uuid.uuid4())
        attrs.setdefault("trace_id", trace_id)
        stub = _StubSpan(name=name, attributes=dict(attrs), started_at=time.time())
        if self._tracer is not None:
            with self._tracer.start_as_current_span(name) as real:
                for k, v in attrs.items():
                    if v is not None:
                        real.set_attribute(k, v)
                try:
                    yield stub
                    real.set_status(_ot_trace.StatusCode.OK)  # type: ignore[arg-type]
                except BaseException as exc:
                    real.record_exception(exc)
                    real.set_status(_ot_trace.StatusCode.ERROR)  # type: ignore[arg-type]
                    stub.record_exception(exc)
                    raise
                finally:
                    stub.ended_at = time.time()
                    with self._lock:
                        self._spans.append(stub)
            return

        try:
            yield stub
            stub.status = "ok"
        except BaseException as exc:
            stub.record_exception(exc)
            raise
        finally:
            stub.ended_at = time.time()
            with self._lock:
                self._spans.append(stub)

    def recorded(self) -> list[_StubSpan]:
        """Snapshot of spans — used by tests; not part of the OTel surface."""
        with self._lock:
            return list(self._spans)


# ---- Process-wide singleton -------------------------------------------------


_TRACER_SINGLETON: Tracer | None = None
_TRACER_LOCK = threading.Lock()


def get_tracer(service_name: str = "judge-agent") -> Tracer:
    global _TRACER_SINGLETON
    if _TRACER_SINGLETON is None:
        with _TRACER_LOCK:
            if _TRACER_SINGLETON is None:
                _TRACER_SINGLETON = Tracer(service_name)
    return _TRACER_SINGLETON
