"""Per-verdict and per-tenant cost accounting.

v5 §OPERATIONS:
  - Per-verdict token cap = 2 × profile token-budget SLO (hard stop → abstain).
  - Per-tenant daily caps from env: TENANT_<id>_TOKEN_CAP_DAILY,
    TENANT_<id>_USD_CAP_DAILY.
  - Prometheus gauges: cost_per_verdict, tenant_daily_usd.

Every provider call must pass through this ledger via `record()`. The raise
semantics are:

    BudgetExhausted(...)   — per-verdict or per-tenant hard stop.

The caller (cache wrapper) converts these into
`abstention.reason = "budget_exhausted"` on the orchestrator side.

`prometheus_client` is optional; a no-op shim lets tests run offline.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from datetime import date

import structlog

logger = structlog.get_logger(__name__)


class BudgetExhausted(RuntimeError):
    """Raised when a per-verdict or per-tenant cap has been exceeded."""

    def __init__(self, scope: str, reason: str, usage: float, cap: float) -> None:
        super().__init__(f"budget exhausted ({scope}): {reason}")
        self.scope = scope
        self.reason = reason
        self.usage = usage
        self.cap = cap


# ---------------------------------------------------------------------------
# Prometheus shim (optional dep)
# ---------------------------------------------------------------------------

class _NoOpGauge:
    def labels(self, *_a: object, **_kw: object) -> _NoOpGauge:  # noqa: D401
        return self

    def set(self, _v: float) -> None:
        return None

    def inc(self, _v: float = 1.0) -> None:
        return None


def _get_gauge(name: str, documentation: str, labelnames: tuple[str, ...]):  # noqa: ANN202
    try:
        from prometheus_client import Gauge  # noqa: PLC0415

        try:
            return Gauge(name, documentation, labelnames)
        except ValueError:
            # Duplicate registration (test re-imports); look up the existing one.
            from prometheus_client import REGISTRY  # noqa: PLC0415

            collector = REGISTRY._names_to_collectors.get(name)  # type: ignore[attr-defined]
            if collector is not None:
                return collector
            return _NoOpGauge()
    except ImportError:
        return _NoOpGauge()


_cost_per_verdict_gauge = _get_gauge(
    "judge_cost_per_verdict_usd",
    "Cost of a single verdict in USD, labeled by tenant / profile.",
    ("tenant_id", "profile"),
)
_tenant_daily_usd_gauge = _get_gauge(
    "judge_tenant_daily_usd",
    "Rolling daily USD spent per tenant.",
    ("tenant_id",),
)
_tenant_daily_tokens_gauge = _get_gauge(
    "judge_tenant_daily_tokens",
    "Rolling daily tokens spent per tenant.",
    ("tenant_id",),
)


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

@dataclass
class _VerdictUsage:
    verdict_id: str
    tenant_id: str
    profile: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    # Per-verdict hard stop: 2 × profile token-budget SLO (injected by caller).
    token_budget_cap: int = 0
    started_at: float = field(default_factory=time.time)
    stopped_reason: str | None = None


@dataclass
class _TenantBucket:
    tenant_id: str
    date_key: str                     # YYYY-MM-DD local day
    tokens: int = 0
    usd: float = 0.0


class CostLedger:
    """Thread-safe, in-process accounting.

    One ledger per process; state survives for the process lifetime. A
    persistent store (audit trail) is expected outside this class —
    downstream can scrape the Prometheus gauges or the `iter_events()`.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._verdicts: dict[str, _VerdictUsage] = {}
        self._tenant_buckets: dict[str, _TenantBucket] = {}
        # Per-verdict events. Bounded at ~10k; emitter reads and drains.
        self._events: list[dict[str, object]] = []

    # ---------------------------------------------------------------- lifecycle

    def open_verdict(
        self,
        *,
        verdict_id: str,
        tenant_id: str,
        profile: str,
        profile_token_budget: int,
    ) -> None:
        """Register a new verdict. Hard stop = 2 × profile token budget."""
        with self._lock:
            if verdict_id in self._verdicts:
                raise ValueError(f"verdict {verdict_id} already open")
            self._verdicts[verdict_id] = _VerdictUsage(
                verdict_id=verdict_id,
                tenant_id=tenant_id,
                profile=profile,
                token_budget_cap=profile_token_budget * 2,
            )

    def close_verdict(self, verdict_id: str, *, reason: str | None = None) -> _VerdictUsage:
        with self._lock:
            usage = self._verdicts.pop(verdict_id, None)
            if usage is None:
                raise KeyError(f"verdict {verdict_id} not open")
            usage.stopped_reason = reason or "closed"
            _cost_per_verdict_gauge.labels(
                tenant_id=usage.tenant_id, profile=usage.profile
            ).set(usage.cost_usd)
            self._events.append(
                {
                    "type": "verdict_close",
                    "verdict_id": verdict_id,
                    "tenant_id": usage.tenant_id,
                    "profile": usage.profile,
                    "tokens_in": usage.tokens_in,
                    "tokens_out": usage.tokens_out,
                    "cost_usd": usage.cost_usd,
                    "reason": usage.stopped_reason,
                    "ts": time.time(),
                }
            )
            return usage

    # ---------------------------------------------------------------- record

    def record(
        self,
        *,
        verdict_id: str,
        tenant_id: str,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
    ) -> None:
        """Add a provider-call cost. Raises BudgetExhausted on cap breach.

        The order matters: we check per-tenant caps FIRST (cheaper and more
        important; a bad tenant must be stopped before a verdict balloons),
        then per-verdict caps. Both caps raise the same exception type.
        """
        with self._lock:
            # Per-tenant bucket.
            bucket = self._get_bucket(tenant_id)
            new_tokens = bucket.tokens + tokens_in + tokens_out
            new_usd = bucket.usd + cost_usd
            token_cap = _env_int(f"TENANT_{tenant_id}_TOKEN_CAP_DAILY")
            usd_cap = _env_float(f"TENANT_{tenant_id}_USD_CAP_DAILY")
            if token_cap is not None and new_tokens > token_cap:
                raise BudgetExhausted(
                    "tenant", "daily_token_cap", float(new_tokens), float(token_cap)
                )
            if usd_cap is not None and new_usd > usd_cap:
                raise BudgetExhausted(
                    "tenant", "daily_usd_cap", new_usd, usd_cap
                )
            # Per-verdict.
            usage = self._verdicts.get(verdict_id)
            if usage is None:
                # Caller forgot to open_verdict. Not a crash — we still bill
                # the tenant, but we log and skip per-verdict accounting.
                logger.warning(
                    "cost_ledger.no_open_verdict",
                    verdict_id=verdict_id,
                    tenant_id=tenant_id,
                )
            else:
                post_tokens = usage.tokens_in + tokens_in + usage.tokens_out + tokens_out
                if usage.token_budget_cap and post_tokens > usage.token_budget_cap:
                    raise BudgetExhausted(
                        "verdict",
                        "verdict_token_cap",
                        float(post_tokens),
                        float(usage.token_budget_cap),
                    )
                usage.tokens_in += tokens_in
                usage.tokens_out += tokens_out
                usage.cost_usd += cost_usd
            # Commit bucket only after both checks pass.
            bucket.tokens = new_tokens
            bucket.usd = new_usd
            _tenant_daily_usd_gauge.labels(tenant_id=tenant_id).set(new_usd)
            _tenant_daily_tokens_gauge.labels(tenant_id=tenant_id).set(new_tokens)

    # ---------------------------------------------------------------- read

    def verdict_usage(self, verdict_id: str) -> _VerdictUsage | None:
        with self._lock:
            usage = self._verdicts.get(verdict_id)
            if usage is None:
                return None
            # Return a copy so external reads cannot mutate.
            return _VerdictUsage(
                verdict_id=usage.verdict_id,
                tenant_id=usage.tenant_id,
                profile=usage.profile,
                tokens_in=usage.tokens_in,
                tokens_out=usage.tokens_out,
                cost_usd=usage.cost_usd,
                token_budget_cap=usage.token_budget_cap,
                started_at=usage.started_at,
                stopped_reason=usage.stopped_reason,
            )

    def tenant_daily(self, tenant_id: str) -> tuple[int, float]:
        with self._lock:
            bucket = self._get_bucket(tenant_id)
            return bucket.tokens, bucket.usd

    def drain_events(self) -> list[dict[str, object]]:
        with self._lock:
            out = list(self._events)
            self._events.clear()
            return out

    # ---------------------------------------------------------------- internals

    def _get_bucket(self, tenant_id: str) -> _TenantBucket:
        today = date.today().isoformat()
        bucket = self._tenant_buckets.get(tenant_id)
        if bucket is None or bucket.date_key != today:
            bucket = _TenantBucket(tenant_id=tenant_id, date_key=today)
            self._tenant_buckets[tenant_id] = bucket
        return bucket


# Process-wide singleton. Caller code uses `get_ledger()` so tests can reset.

_ledger: CostLedger | None = None
_ledger_lock = threading.Lock()


def get_ledger() -> CostLedger:
    global _ledger
    with _ledger_lock:
        if _ledger is None:
            _ledger = CostLedger()
        return _ledger


def reset_ledger_for_tests() -> None:
    """Reset the singleton. Tests ONLY."""
    global _ledger
    with _ledger_lock:
        _ledger = CostLedger()


# ---------------------------------------------------------------------------
# Env helpers
# ---------------------------------------------------------------------------

def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        logger.warning("cost_ledger.bad_env_int", name=name, value=raw)
        return None


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        logger.warning("cost_ledger.bad_env_float", name=name, value=raw)
        return None
