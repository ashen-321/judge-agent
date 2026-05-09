"""SLO burn-rate engine (v5 §OPERATIONS).

Burn-rate windows (per-profile):
  Fast burn : 2% of budget in 1h AND 5% in 6h                -> page
  Slow burn : 10% in 3d AND 10% in 1d                        -> ticket
  Release-gate breach (ECE / coverage / invariants)          -> page + auto-hold promotions

This module contains
- ``BurnRateWindow`` / ``BurnRate``: pure data classes describing the rules.
- ``SLOEngine``: generates Prometheus-rule YAML from ``config/profiles/*.yaml``.
  ``scripts/gen_alerts.py`` is the only supported path for writing
  ``config/alerts/*.yaml`` — this keeps SLOs and alert rules in lockstep.

The engine is deliberately declarative: no scraping, no metric updates. Those
live in ``judge/observability/metrics.py``. Alertmanager / PagerDuty interprets
the rules we emit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml


# ---- Data ------------------------------------------------------------------


@dataclass(frozen=True)
class BurnRateWindow:
    """A single fast- or slow-burn window threshold."""

    name: str
    fast_window: str
    fast_threshold: float
    slow_window: str
    slow_threshold: float
    severity: str
    for_: str
    runbook: str

    def as_prom_expr(self, metric_prefix: str, profile: str) -> str:
        return (
            f"({metric_prefix}_burn_{self.fast_window}{{profile=\"{profile}\"}} > {self.fast_threshold}) and "
            f"({metric_prefix}_burn_{self.slow_window}{{profile=\"{profile}\"}} > {self.slow_threshold})"
        )


@dataclass(frozen=True)
class BurnRate:
    """Burn-rate policy — both fast and slow windows."""

    fast: BurnRateWindow
    slow: BurnRateWindow


DEFAULT_LATENCY_BURN = BurnRate(
    fast=BurnRateWindow(
        name="LatencyFastBurn",
        fast_window="1h",
        fast_threshold=0.02,
        slow_window="6h",
        slow_threshold=0.05,
        severity="page",
        for_="5m",
        runbook="latency_slo_breach",
    ),
    slow=BurnRateWindow(
        name="LatencySlowBurn",
        fast_window="1d",
        fast_threshold=0.10,
        slow_window="3d",
        slow_threshold=0.10,
        severity="ticket",
        for_="1h",
        runbook="latency_slo_breach",
    ),
)


DEFAULT_ERROR_RATE_BURN = BurnRate(
    fast=BurnRateWindow(
        name="ErrorRateFastBurn",
        fast_window="1h",
        fast_threshold=0.02,
        slow_window="6h",
        slow_threshold=0.05,
        severity="page",
        for_="5m",
        runbook="error_rate_slo_breach",
    ),
    slow=BurnRateWindow(
        name="ErrorRateSlowBurn",
        fast_window="1d",
        fast_threshold=0.10,
        slow_window="3d",
        slow_threshold=0.10,
        severity="ticket",
        for_="1h",
        runbook="error_rate_slo_breach",
    ),
)


# ---- Engine ----------------------------------------------------------------


@dataclass
class ProfileSLO:
    """Pulled directly from ``config/profiles/<id>.yaml``."""

    id: str
    display_name: str
    enabled: bool
    p50_latency_s: float
    p95_latency_s: float
    token_budget: int
    cost_target_usd_p95: float


@dataclass
class SLOEngine:
    """Generates Prometheus-rule YAML for judge SLOs.

    Usage from ``scripts/gen_alerts.py``::

        engine = SLOEngine.from_profile_dir(Path("config/profiles"))
        engine.write_alerts(Path("config/alerts"))
    """

    profiles: list[ProfileSLO]
    latency_burn: BurnRate = field(default_factory=lambda: DEFAULT_LATENCY_BURN)
    error_rate_burn: BurnRate = field(default_factory=lambda: DEFAULT_ERROR_RATE_BURN)

    # ---- ingestion ---------------------------------------------------------

    @classmethod
    def from_profile_dir(cls, profile_dir: Path) -> SLOEngine:
        profiles: list[ProfileSLO] = []
        for yml in sorted(profile_dir.glob("*.yaml")):
            with yml.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            slo = data.get("slo", {})
            profiles.append(
                ProfileSLO(
                    id=data.get("id", yml.stem),
                    display_name=data.get("display_name", yml.stem),
                    enabled=bool(data.get("enabled", False)),
                    p50_latency_s=float(slo.get("p50_latency_s", 0)),
                    p95_latency_s=float(slo.get("p95_latency_s", 0)),
                    token_budget=int(slo.get("token_budget", 0)),
                    cost_target_usd_p95=float(slo.get("cost_target_usd_p95", 0.0)),
                )
            )
        return cls(profiles=profiles)

    def enabled_profiles(self) -> list[ProfileSLO]:
        return [p for p in self.profiles if p.enabled]

    # ---- rule emission -----------------------------------------------------

    def _latency_group(self) -> dict[str, Any]:
        enabled = self.enabled_profiles()
        fast_or = " or ".join(
            f"(({self.latency_burn.fast.as_prom_expr('judge_latency_error_budget', p.id)}))"
            for p in enabled
        ) or "vector(0)"
        slow_or = " or ".join(
            f"(({self.latency_burn.slow.as_prom_expr('judge_latency_error_budget', p.id)}))"
            for p in enabled
        ) or "vector(0)"
        return {
            "name": "judge_slo_latency",
            "rules": [
                {
                    "alert": "JudgeLatencyFastBurn",
                    "expr": fast_or,
                    "for": self.latency_burn.fast.for_,
                    "labels": {
                        "severity": self.latency_burn.fast.severity,
                        "runbook": self.latency_burn.fast.runbook,
                    },
                    "annotations": {
                        "summary": "Judge latency SLO fast-burn on {{ $labels.profile }}",
                        "description": (
                            "Error budget burning >"
                            f"{int(self.latency_burn.fast.fast_threshold*100)}%/"
                            f"{self.latency_burn.fast.fast_window} and >"
                            f"{int(self.latency_burn.fast.slow_threshold*100)}%/"
                            f"{self.latency_burn.fast.slow_window}."
                        ),
                    },
                },
                {
                    "alert": "JudgeLatencySlowBurn",
                    "expr": slow_or,
                    "for": self.latency_burn.slow.for_,
                    "labels": {
                        "severity": self.latency_burn.slow.severity,
                        "runbook": self.latency_burn.slow.runbook,
                    },
                    "annotations": {
                        "summary": "Judge latency SLO slow-burn on {{ $labels.profile }}",
                    },
                },
            ],
        }

    def _error_rate_group(self) -> dict[str, Any]:
        return {
            "name": "judge_slo_error_rate",
            "rules": [
                {
                    "alert": "JudgeErrorRateFastBurn",
                    "expr": (
                        f"(judge_error_rate_burn_{self.error_rate_burn.fast.fast_window} > "
                        f"{self.error_rate_burn.fast.fast_threshold}) and "
                        f"(judge_error_rate_burn_{self.error_rate_burn.fast.slow_window} > "
                        f"{self.error_rate_burn.fast.slow_threshold})"
                    ),
                    "for": self.error_rate_burn.fast.for_,
                    "labels": {
                        "severity": self.error_rate_burn.fast.severity,
                        "runbook": self.error_rate_burn.fast.runbook,
                    },
                    "annotations": {"summary": "Judge error-rate SLO fast-burn"},
                },
                {
                    "alert": "JudgeErrorRateSlowBurn",
                    "expr": (
                        f"(judge_error_rate_burn_{self.error_rate_burn.slow.fast_window} > "
                        f"{self.error_rate_burn.slow.fast_threshold}) and "
                        f"(judge_error_rate_burn_{self.error_rate_burn.slow.slow_window} > "
                        f"{self.error_rate_burn.slow.slow_threshold})"
                    ),
                    "for": self.error_rate_burn.slow.for_,
                    "labels": {
                        "severity": self.error_rate_burn.slow.severity,
                        "runbook": self.error_rate_burn.slow.runbook,
                    },
                    "annotations": {"summary": "Judge error-rate SLO slow-burn"},
                },
            ],
        }

    def _calibration_group(self) -> dict[str, Any]:
        return {
            "name": "judge_calibration_gates",
            "rules": [
                {
                    "alert": "CanaryECERegression",
                    "expr": "judge_canary_ece_debiased - judge_canary_ece_debiased_baseline > 0.015",
                    "for": "15m",
                    "labels": {
                        "severity": "page",
                        "action": "hold_promotions",
                        "runbook": "calibration_regression",
                    },
                    "annotations": {"summary": "Canary ECE regressed by >1.5pp — auto-hold promotions"},
                },
                {
                    "alert": "CanaryCoverageDrift",
                    "expr": "abs(judge_canary_cp_coverage - judge_canary_cp_coverage_target) > 0.02",
                    "for": "15m",
                    "labels": {
                        "severity": "page",
                        "action": "hold_promotions",
                        "runbook": "calibration_regression",
                    },
                    "annotations": {"summary": "Canary CP coverage drifted >2pp from nominal"},
                },
                {
                    "alert": "ACIShadowDrift7d",
                    "expr": "abs(judge_shadow_aci_coverage - judge_shadow_aci_target) > 0.02",
                    "for": "7d",
                    "labels": {
                        "severity": "ticket",
                        "action": "switch_to_aci",
                        "runbook": "calibration_regression",
                    },
                    "annotations": {"summary": "Shadow ACI coverage drifted >2pp for 7 days — switch quantile"},
                },
                {
                    "alert": "AgreementInvariantBreach",
                    "expr": "judge_canary_agreement_invariant_fail_rate > 0.05",
                    "for": "15m",
                    "labels": {
                        "severity": "page",
                        "action": "hold_promotions",
                        "runbook": "calibration_regression",
                    },
                    "annotations": {
                        "summary": "§A.5 / §5.1b agreement invariant failing on >5% canary"
                    },
                },
            ],
        }

    def _cost_group(self) -> dict[str, Any]:
        return {
            "name": "judge_cost_budgets",
            "rules": [
                {
                    "alert": "VerdictCostP95AboveTarget",
                    "expr": (
                        "histogram_quantile(0.95, rate(judge_verdict_cost_usd_bucket[15m])) > "
                        "judge_profile_cost_target_usd_p95"
                    ),
                    "for": "15m",
                    "labels": {"severity": "ticket", "runbook": "cost_overrun"},
                    "annotations": {
                        "summary": "p95 cost-per-verdict above profile target on {{ $labels.profile }}"
                    },
                },
                {
                    "alert": "TenantDailyCostCapNearExhaustion",
                    "expr": "(judge_tenant_daily_cost_usd / judge_tenant_daily_cost_cap_usd) > 0.85",
                    "for": "5m",
                    "labels": {"severity": "ticket", "runbook": "cost_overrun"},
                    "annotations": {
                        "summary": "Tenant {{ $labels.tenant_id }} at 85% of daily USD cap"
                    },
                },
                {
                    "alert": "TenantDailyTokenCapExhausted",
                    "expr": "judge_tenant_daily_tokens >= judge_tenant_daily_token_cap",
                    "for": "1m",
                    "labels": {"severity": "page", "runbook": "cost_overrun"},
                    "annotations": {
                        "summary": "Tenant {{ $labels.tenant_id }} exceeded daily token cap"
                    },
                },
            ],
        }

    def _provider_drift_group(self) -> dict[str, Any]:
        return {
            "name": "judge_provider_drift",
            "rules": [
                {
                    "alert": "ProviderDriftDetected",
                    "expr": "judge_provider_drift_distance > judge_provider_drift_threshold",
                    "for": "15m",
                    "labels": {
                        "severity": "ticket",
                        "action": "optional_quarantine",
                        "runbook": "provider_drift",
                    },
                    "annotations": {
                        "summary": "Drift canary triggered on {{ $labels.model_id }}",
                        "description": (
                            "Levenshtein+embedding distance on canonical prompt exceeds threshold."
                        ),
                    },
                },
                {
                    "alert": "ProviderDriftProbeStale",
                    "expr": "time() - judge_provider_drift_probe_last_ts > 1200",
                    "for": "5m",
                    "labels": {"severity": "page", "runbook": "provider_drift"},
                    "annotations": {
                        "summary": "Provider drift probe has not run in >20 minutes"
                    },
                },
            ],
        }

    # ---- file emission -----------------------------------------------------

    def rule_files(self) -> dict[str, dict[str, Any]]:
        """Map of file stem -> Prometheus rules document.

        Keys match what's already under ``config/alerts/`` so that
        ``gen_alerts.py --check`` produces a diff against the checked-in set.
        """
        return {
            "slo_latency": {"groups": [self._latency_group()]},
            "slo_error_rate": {"groups": [self._error_rate_group()]},
            "calibration_gates": {"groups": [self._calibration_group()]},
            "cost_budgets": {"groups": [self._cost_group()]},
            "provider_drift": {"groups": [self._provider_drift_group()]},
        }

    def write_alerts(self, out_dir: Path) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for name, doc in self.rule_files().items():
            path = out_dir / f"{name}.yaml"
            with path.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(doc, fh, sort_keys=False)
            written.append(path)
        return written

    def alert_names(self) -> Iterable[str]:
        """Stable list used by test harnesses to assert coverage."""
        for doc in self.rule_files().values():
            for group in doc["groups"]:
                for rule in group["rules"]:
                    yield rule["alert"]
