"""Prometheus metrics for every v5 §OBSERVABILITY signal.

Metric surface (one label set per series):
  - per-axis score histograms                -> judge_axis_score
  - per-verifier latency / error rate         -> judge_verifier_latency_seconds, judge_verifier_errors_total
  - calibration quality                       -> judge_ece_*, judge_brier_*, judge_aurc
  - conformal coverage                        -> judge_cp_coverage, judge_aps_coverage, judge_aci_alpha
  - N_eff / DS vs ESS gap                     -> judge_n_eff, judge_ds_ess_loglik_gap_nats
  - jury agreement / shadow disagreement      -> judge_jury_agreement, judge_shadow_disagreement
  - canary invariant failure rate             -> judge_canary_invariant_fail_rate, judge_shadow_promo_eligible
  - semantic entropy / NLI fallback           -> judge_semantic_entropy, judge_nli_fallback_total
  - cost per-tenant / per-verdict             -> judge_verdict_cost_usd, judge_tenant_daily_cost_usd
  - provider drift distance                   -> judge_provider_drift_distance, judge_provider_drift_probe_last_ts
  - SLO burn-rates (fast/slow)                -> judge_latency_error_budget_burn_*, judge_error_rate_burn_*
  - tenant token caps                         -> judge_tenant_daily_tokens, judge_tenant_daily_token_cap

If prometheus_client is unavailable, a stub recorder with the same surface is
returned; tests can introspect `Metrics._samples`.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Any

try:  # pragma: no cover - exercised only at import time
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

    _PROM_AVAILABLE = True
except Exception:  # pragma: no cover
    _PROM_AVAILABLE = False
    CollectorRegistry = Counter = Gauge = Histogram = None  # type: ignore


# --- Stub recorder used when prometheus_client is absent -------------------


class _StubMetric:
    """Records observations in-memory; exposes the same surface as the real client."""

    def __init__(self, name: str, labelnames: list[str] | None = None) -> None:
        self.name = name
        self.labelnames = labelnames or []
        self._lock = threading.Lock()
        self._samples: dict[tuple[tuple[str, str], ...], list[float]] = defaultdict(list)

    def labels(self, **labels: str) -> _StubMetric:
        key = tuple(sorted(labels.items()))
        self._current_label_key = key
        return self

    def _key(self) -> tuple[tuple[str, str], ...]:
        return getattr(self, "_current_label_key", tuple())

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._samples[self._key()].append(amount)

    def observe(self, value: float) -> None:
        with self._lock:
            self._samples[self._key()].append(value)

    def set(self, value: float) -> None:
        with self._lock:
            self._samples[self._key()] = [value]

    def snapshot(self) -> dict[tuple[tuple[str, str], ...], list[float]]:
        with self._lock:
            return {k: list(v) for k, v in self._samples.items()}


# --- Canonical metric set ---------------------------------------------------

AXES = (
    "logical",
    "math",
    "grounding",
    "novelty",
    "feasibility",
    "fragility",
    "reproducibility",
    "risk",
)

PROFILES = ("quick_screen", "standard_research", "engineering", "math_proof", "safety_critical")

VERDICT_LABELS = ("Likely_Flawed", "Unverified", "Conditionally_Trustworthy", "Trustworthy")


class Metrics:
    """Single entry-point for every judge metric.

    Call the `observe_*`/`inc_*` helpers from verifiers, aggregator, emitter,
    scripts. Helpers are cheap enough to inline on every verdict.
    """

    def __init__(self, registry: Any = None) -> None:
        self._registry = registry if _PROM_AVAILABLE else None
        self._samples: dict[str, _StubMetric] = {}
        self._build_metrics()

    # ---- factory helpers --------------------------------------------------

    def _hist(self, name: str, doc: str, labels: list[str], buckets: list[float] | None = None) -> Any:
        if _PROM_AVAILABLE:
            kwargs: dict[str, Any] = {"registry": self._registry}
            if buckets:
                kwargs["buckets"] = buckets
            return Histogram(name, doc, labels, **kwargs)
        h = _StubMetric(name, labels)
        self._samples[name] = h
        return h

    def _counter(self, name: str, doc: str, labels: list[str]) -> Any:
        if _PROM_AVAILABLE:
            return Counter(name, doc, labels, registry=self._registry)
        c = _StubMetric(name, labels)
        self._samples[name] = c
        return c

    def _gauge(self, name: str, doc: str, labels: list[str]) -> Any:
        if _PROM_AVAILABLE:
            return Gauge(name, doc, labels, registry=self._registry)
        g = _StubMetric(name, labels)
        self._samples[name] = g
        return g

    def _build_metrics(self) -> None:
        # Per-axis score histograms
        self.axis_score = self._hist(
            "judge_axis_score",
            "Per-axis scalar score in [0,1].",
            ["axis", "profile"],
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        )
        # Verifier latency and error rate
        self.verifier_latency = self._hist(
            "judge_verifier_latency_seconds",
            "Wall-clock latency per verifier invocation.",
            ["verifier_id", "profile"],
            buckets=[0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600],
        )
        self.verifier_errors = self._counter(
            "judge_verifier_errors_total",
            "Error count per verifier.",
            ["verifier_id", "error_class", "profile"],
        )
        self.verifier_invocations = self._counter(
            "judge_verifier_invocations_total",
            "Total verifier invocations (for error-rate computations).",
            ["verifier_id", "profile"],
        )
        # Calibration quality
        self.ece_binned = self._gauge(
            "judge_canary_ece_binned",
            "Binned ECE on canary set (dashboard only; not a release gate).",
            ["calibration_set_id"],
        )
        self.ece_debiased = self._gauge(
            "judge_canary_ece_debiased",
            "Debiased ECE on canary set (release-gate scalar).",
            ["calibration_set_id"],
        )
        self.ece_debiased_baseline = self._gauge(
            "judge_canary_ece_debiased_baseline",
            "Baseline debiased ECE (previous release).",
            ["calibration_set_id"],
        )
        self.ece_classwise = self._gauge(
            "judge_canary_ece_classwise",
            "Class-wise ECE (per label class).",
            ["calibration_set_id", "label"],
        )
        self.brier_top = self._gauge(
            "judge_brier_top_label", "Brier score (top label).", ["calibration_set_id"]
        )
        self.brier_multiclass = self._gauge(
            "judge_brier_multiclass", "Multi-class Brier score.", ["calibration_set_id"]
        )
        self.aurc = self._gauge(
            "judge_aurc",
            "Area under risk-coverage curve (selective prediction).",
            ["calibration_set_id", "coverage"],
        )
        # Conformal coverage
        self.cp_coverage = self._gauge(
            "judge_canary_cp_coverage",
            "Regression-CP empirical coverage (Split-CP).",
            ["calibration_set_id"],
        )
        self.cp_coverage_target = self._gauge(
            "judge_canary_cp_coverage_target",
            "Target coverage (1 - alpha).",
            ["calibration_set_id"],
        )
        self.aps_coverage = self._gauge(
            "judge_canary_aps_coverage", "APS/RAPS coverage on the label.", ["calibration_set_id"]
        )
        self.aci_alpha = self._gauge(
            "judge_shadow_aci_alpha", "Shadow ACI alpha_t.", ["calibration_set_id"]
        )
        self.aci_coverage = self._gauge(
            "judge_shadow_aci_coverage", "Shadow ACI empirical coverage.", ["calibration_set_id"]
        )
        self.aci_target = self._gauge(
            "judge_shadow_aci_target", "Shadow ACI target coverage.", ["calibration_set_id"]
        )
        # N_eff / DS vs ESS
        self.n_eff = self._hist(
            "judge_n_eff_distribution",
            "N_eff of active channels at verdict time.",
            ["profile"],
            buckets=[0.5, 1, 1.5, 2, 3, 4, 6, 8, 12],
        )
        self.ds_ess_gap = self._gauge(
            "judge_ds_ess_loglik_gap_nats",
            "DS vs ESS held-out log-likelihood gap (nats/item).",
            ["calibration_set_id"],
        )
        # Jury agreement
        self.jury_agreement = self._hist(
            "judge_jury_agreement_rate",
            "Jury agreement rate on final label.",
            ["profile"],
            buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        )
        self.shadow_disagreement = self._counter(
            "judge_shadow_disagreement_total",
            "Shadow-judge disagreement events.",
            ["profile", "delta_bucket"],
        )
        # Canary invariant / promotion
        self.canary_invariant_fail = self._gauge(
            "judge_canary_agreement_invariant_fail_rate",
            "Fraction of canary items failing §A.5 / §5.1b agreement invariant.",
            ["calibration_set_id"],
        )
        self.shadow_promo_eligible = self._gauge(
            "judge_shadow_promotion_eligible",
            "1 if shadow-mode promotion eligibility satisfied; else 0.",
            ["calibration_set_id"],
        )
        # Semantic entropy / NLI fallback
        self.semantic_entropy = self._hist(
            "judge_semantic_entropy",
            "Semantic entropy distribution across verdicts.",
            ["profile"],
            buckets=[0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
        )
        self.nli_fallback = self._counter(
            "judge_nli_fallback_total",
            "Count of semantic entropy computations that fell back from NLI to string-match.",
            ["profile", "reason"],
        )
        # Cost
        self.verdict_cost = self._hist(
            "judge_verdict_cost_usd",
            "Per-verdict USD cost.",
            ["profile", "tenant_id"],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50],
        )
        self.tenant_daily_cost = self._gauge(
            "judge_tenant_daily_cost_usd", "Rolling per-tenant daily USD.", ["tenant_id"]
        )
        self.tenant_daily_cost_cap = self._gauge(
            "judge_tenant_daily_cost_cap_usd", "Configured tenant daily USD cap.", ["tenant_id"]
        )
        self.tenant_daily_tokens = self._gauge(
            "judge_tenant_daily_tokens", "Rolling per-tenant daily tokens.", ["tenant_id"]
        )
        self.tenant_daily_token_cap = self._gauge(
            "judge_tenant_daily_token_cap", "Configured tenant daily token cap.", ["tenant_id"]
        )
        # Provider drift
        self.provider_drift_distance = self._gauge(
            "judge_provider_drift_distance",
            "Latest canonical-prompt drift distance for the model.",
            ["model_id", "provider"],
        )
        self.provider_drift_threshold = self._gauge(
            "judge_provider_drift_threshold",
            "Configured drift threshold for the model.",
            ["model_id", "provider"],
        )
        self.provider_drift_last_ts = self._gauge(
            "judge_provider_drift_probe_last_ts",
            "Unix ts of the last drift probe for the model.",
            ["model_id", "provider"],
        )
        # Latency SLO burn-rate windows
        self.latency_burn_1h = self._gauge(
            "judge_latency_error_budget_burn_1h", "Latency error-budget burn over 1h.", ["profile"]
        )
        self.latency_burn_6h = self._gauge(
            "judge_latency_error_budget_burn_6h", "Latency error-budget burn over 6h.", ["profile"]
        )
        self.latency_burn_1d = self._gauge(
            "judge_latency_error_budget_burn_1d", "Latency error-budget burn over 1 day.", ["profile"]
        )
        self.latency_burn_3d = self._gauge(
            "judge_latency_error_budget_burn_3d", "Latency error-budget burn over 3 days.", ["profile"]
        )
        # Error-rate SLO burn-rate windows
        self.err_burn_1h = self._gauge(
            "judge_error_rate_burn_1h", "Error-rate error-budget burn over 1h.", ["profile"]
        )
        self.err_burn_6h = self._gauge(
            "judge_error_rate_burn_6h", "Error-rate error-budget burn over 6h.", ["profile"]
        )
        self.err_burn_1d = self._gauge(
            "judge_error_rate_burn_1d", "Error-rate error-budget burn over 1 day.", ["profile"]
        )
        self.err_burn_3d = self._gauge(
            "judge_error_rate_burn_3d", "Error-rate error-budget burn over 3 days.", ["profile"]
        )
        # Verdict-level counters
        self.verdict_emitted = self._counter(
            "judge_verdict_emitted_total", "Verdicts emitted.", ["profile", "label", "abstained"]
        )
        self.verdict_latency = self._hist(
            "judge_verdict_latency_seconds",
            "End-to-end judge() latency.",
            ["profile"],
            buckets=[1, 2, 5, 10, 20, 45, 60, 120, 180, 300, 600, 900],
        )

    # ---- convenience observers --------------------------------------------

    def observe_axis(self, axis: str, profile: str, score: float) -> None:
        self.axis_score.labels(axis=axis, profile=profile).observe(score)

    def time_verifier(self, verifier_id: str, profile: str) -> _VerifierTimer:
        return _VerifierTimer(self, verifier_id, profile)

    def inc_verifier_error(self, verifier_id: str, error_class: str, profile: str) -> None:
        self.verifier_errors.labels(
            verifier_id=verifier_id, error_class=error_class, profile=profile
        ).inc()

    def observe_verdict_cost(self, profile: str, tenant_id: str, usd: float) -> None:
        self.verdict_cost.labels(profile=profile, tenant_id=tenant_id).observe(usd)

    def observe_verdict_latency(self, profile: str, seconds: float) -> None:
        self.verdict_latency.labels(profile=profile).observe(seconds)

    def inc_verdict_emitted(self, profile: str, label: str, abstained: bool) -> None:
        self.verdict_emitted.labels(profile=profile, label=label, abstained=str(abstained)).inc()

    def observe_semantic_entropy(self, profile: str, value: float) -> None:
        self.semantic_entropy.labels(profile=profile).observe(value)

    def observe_n_eff(self, profile: str, value: float) -> None:
        self.n_eff.labels(profile=profile).observe(value)

    def observe_jury_agreement(self, profile: str, value: float) -> None:
        self.jury_agreement.labels(profile=profile).observe(value)

    def set_provider_drift(
        self, model_id: str, provider: str, distance: float, threshold: float
    ) -> None:
        self.provider_drift_distance.labels(model_id=model_id, provider=provider).set(distance)
        self.provider_drift_threshold.labels(model_id=model_id, provider=provider).set(threshold)
        self.provider_drift_last_ts.labels(model_id=model_id, provider=provider).set(time.time())


class _VerifierTimer:
    """Context manager that records elapsed time + increments invocation count.

    Usage:
        with metrics.time_verifier("math_cas", "standard_research"):
            result = run_math_cas(...)
    """

    def __init__(self, metrics: Metrics, verifier_id: str, profile: str) -> None:
        self._metrics = metrics
        self._verifier_id = verifier_id
        self._profile = profile
        self._t0 = 0.0

    def __enter__(self) -> _VerifierTimer:
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        elapsed = time.perf_counter() - self._t0
        self._metrics.verifier_latency.labels(
            verifier_id=self._verifier_id, profile=self._profile
        ).observe(elapsed)
        self._metrics.verifier_invocations.labels(
            verifier_id=self._verifier_id, profile=self._profile
        ).inc()
        if exc is not None:
            err_class = type(exc).__name__
            self._metrics.inc_verifier_error(self._verifier_id, err_class, self._profile)


# --- Singleton accessor ------------------------------------------------------


_METRICS_SINGLETON: Metrics | None = None
_METRICS_LOCK = threading.Lock()


def get_metrics() -> Metrics:
    """Process-wide metrics singleton.

    Tests that need isolation should instantiate Metrics() directly with a
    fresh CollectorRegistry and not use this accessor.
    """
    global _METRICS_SINGLETON
    if _METRICS_SINGLETON is None:
        with _METRICS_LOCK:
            if _METRICS_SINGLETON is None:
                reg = CollectorRegistry() if _PROM_AVAILABLE else None
                _METRICS_SINGLETON = Metrics(registry=reg)
    return _METRICS_SINGLETON
