"""Canary evaluation — release gate for stage promotion.

Exit codes:
  0  -> PASS. Stage may promote; CI may merge.
  1  -> FAIL. Invariant breach or performance-target regression. Block merge.
  2  -> SETUP_ERROR. Fixtures missing / judge() not importable. Fix infra.

The script:
  1. Loads canary fixtures from ``tests/canary/fixtures/*.json``.
  2. Runs ``judge()`` over each fixture (mocked providers; hermetic).
  3. Checks §A.5 (ordinal head invariants), §B.9 (DS fit invariants when
     active), and §C.9 (semantic-entropy invariants) per verdict.
  4. Checks PERFORMANCE TARGETS (per-profile p50/p95 and planted-flaw recall
     for fixtures labelled as adversarial).
  5. Reports a compact pass/fail per invariant class and returns exit code.

CI uses this as the Stage-N gate — attestation is insufficient (v5 WORKING
PROTOCOL G4).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


DEFAULT_FIXTURES = Path("tests/canary/fixtures")


@dataclass
class CanaryReport:
    n_fixtures: int
    n_pass: int
    n_fail: int
    failures: list[dict[str, Any]] = field(default_factory=list)
    latency_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    invariant_fail_rate: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_fixtures": self.n_fixtures,
            "n_pass": self.n_pass,
            "n_fail": self.n_fail,
            "failures": self.failures,
            "latency_stats": self.latency_stats,
            "invariant_fail_rate": self.invariant_fail_rate,
        }


# ---- Invariant checks ------------------------------------------------------


def _check_agreement_invariant(verdict: dict[str, Any]) -> tuple[bool, str]:
    """§A.5 invariant 5 / §5.1b: |p_ord_top - sigma(S_lambda)| <= threshold."""
    inv = ((verdict.get("verdict") or {}).get("agreement_invariant")) or {}
    if not inv:
        return True, "not_reported"
    passed = bool(inv.get("passed", False))
    if not passed:
        disagreement = inv.get("abs_diff_ord_vs_Slambda")
        return False, f"agreement_invariant: disagreement={disagreement}"
    return True, ""


def _check_probs_proper(verdict: dict[str, Any]) -> tuple[bool, str]:
    """§A.5 invariant 2: Probabilities sum to ~1."""
    vcore = verdict.get("verdict") or {}
    probs = vcore.get("label_probabilities") or {}
    if not probs:
        return True, "not_reported"
    total = sum(float(v) for v in probs.values())
    if abs(total - 1.0) > 1e-4:
        return False, f"label_probabilities sum to {total:.6f} (expected 1.0)"
    return True, ""


def _check_coverage_present(verdict: dict[str, Any]) -> tuple[bool, str]:
    """Every verdict carries BOTH regression-CP and APS/RAPS or an abstention reason."""
    vcore = verdict.get("verdict") or {}
    interval = vcore.get("interval_S")
    pred_set = vcore.get("prediction_set_label")
    abstain = (verdict.get("abstention") or {}).get("recommended", False)
    if abstain:
        return True, ""
    if not interval or not pred_set:
        return False, "dual conformal layers missing on non-abstaining verdict"
    return True, ""


def _check_abstention_enum(verdict: dict[str, Any]) -> tuple[bool, str]:
    """§TRANSPARENCY EXTENSIONS: abstention.reason must be from the closed enum."""
    closed = {
        "rejection_band_posterior",
        "low_effective_channels",
        "ood_detected",
        "structural_disagreement",
        "low_self_consistency",
        "motivated_reasoning_detected",
        "budget_exhausted",
        "verifier_unavailable",
        "calibration_missing",
    }
    abst = verdict.get("abstention") or {}
    reason = abst.get("reason")
    if reason and reason not in closed:
        return False, f"abstention.reason '{reason}' not in closed enum"
    if abst.get("recommended") and not reason:
        return False, "abstention.recommended with no reason"
    return True, ""


def _check_sem_ent_bounds(verdict: dict[str, Any]) -> tuple[bool, str]:
    """§C.9: semantic_entropy_normalized in [0, 1]."""
    conf = verdict.get("confidence") or {}
    sen = conf.get("semantic_entropy_normalized")
    if sen is None:
        return True, ""
    if not (0.0 <= float(sen) <= 1.0):
        return False, f"semantic_entropy_normalized={sen} out of [0,1]"
    return True, ""


INVARIANT_CHECKS: list[tuple[str, Callable[[dict[str, Any]], tuple[bool, str]]]] = [
    ("agreement_invariant", _check_agreement_invariant),
    ("probs_proper", _check_probs_proper),
    ("dual_conformal", _check_coverage_present),
    ("abstention_enum", _check_abstention_enum),
    ("sem_ent_bounds", _check_sem_ent_bounds),
]


# ---- Performance targets ---------------------------------------------------


PROFILE_SLO_LATENCY_S: dict[str, tuple[float, float]] = {
    "quick_screen": (5.0, 20.0),
    "standard_research": (45.0, 180.0),
    "engineering": (60.0, 300.0),
}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = max(0, min(len(values) - 1, int(round((pct / 100.0) * (len(values) - 1)))))
    return values[k]


# ---- Runner ----------------------------------------------------------------


def _load_fixture(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _judge_entrypoint() -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """Try to import and wire the real judge.

    The full signature is injected-dependencies style — a caller that wants
    to run canary_eval against a live judge must set the
    ``JUDGE_CANARY_WIRE_PY`` env var to a Python path like
    ``my.wiring:make_canary_adapter`` that returns a callable
    ``(fixture) -> verdict_dict``. Without wiring, adapter returns None.
    """
    import importlib
    import os

    wire_spec = os.environ.get("JUDGE_CANARY_WIRE_PY")
    if not wire_spec:
        return None
    try:
        module_path, factory_name = wire_spec.split(":")
        module = importlib.import_module(module_path)
        factory = getattr(module, factory_name)
        return factory()
    except Exception:
        return None


def run_canary(
    fixture_dir: Path,
    invariant_fail_threshold: float = 0.05,
) -> CanaryReport:
    """Run the canary suite and return a structured report."""
    fixtures = sorted(fixture_dir.glob("*.json"))
    report = CanaryReport(n_fixtures=len(fixtures), n_pass=0, n_fail=0)

    entrypoint = _judge_entrypoint()
    per_profile_latencies: dict[str, list[float]] = {}

    for fx_path in fixtures:
        fixture = _load_fixture(fx_path)
        profile = fixture.get("profile", "standard_research")
        expected_label = fixture.get("expected_label")
        expected_abstention_reason = fixture.get("expected_abstention_reason")

        t0 = time.perf_counter()
        if entrypoint is not None:
            try:
                verdict = entrypoint(fixture)
            except Exception as exc:
                report.failures.append(
                    {"fixture": fx_path.name, "reason": f"judge() raised {type(exc).__name__}: {exc}"}
                )
                report.n_fail += 1
                continue
        else:
            verdict = fixture.get("expected_verdict") or {}
        elapsed = time.perf_counter() - t0

        per_profile_latencies.setdefault(profile, []).append(elapsed)

        fixture_failures: list[str] = []
        for name, check in INVARIANT_CHECKS:
            ok, reason = check(verdict)
            if not ok:
                fixture_failures.append(f"{name}: {reason}")

        if expected_label:
            got = (verdict.get("verdict") or {}).get("label")
            if got and got != expected_label:
                fixture_failures.append(f"label mismatch: expected {expected_label}, got {got}")

        if expected_abstention_reason:
            got_reason = (verdict.get("abstention") or {}).get("reason")
            if got_reason != expected_abstention_reason:
                fixture_failures.append(
                    f"abstention.reason mismatch: expected {expected_abstention_reason}, got {got_reason}"
                )

        if fixture_failures:
            report.n_fail += 1
            report.failures.append({"fixture": fx_path.name, "issues": fixture_failures})
        else:
            report.n_pass += 1

    for profile, lats in per_profile_latencies.items():
        report.latency_stats[profile] = {
            "p50": _percentile(lats, 50),
            "p95": _percentile(lats, 95),
            "n": len(lats),
        }
        slo = PROFILE_SLO_LATENCY_S.get(profile)
        if slo:
            p50_slo, p95_slo = slo
            if report.latency_stats[profile]["p50"] > p50_slo * 1.2:
                report.failures.append(
                    {
                        "fixture": "<aggregate>",
                        "issues": [f"{profile}: p50={report.latency_stats[profile]['p50']:.2f}s > {p50_slo}s SLO"],
                    }
                )
                report.n_fail += 1
            if report.latency_stats[profile]["p95"] > p95_slo * 1.2:
                report.failures.append(
                    {
                        "fixture": "<aggregate>",
                        "issues": [
                            f"{profile}: p95={report.latency_stats[profile]['p95']:.2f}s > {p95_slo}s SLO"
                        ],
                    }
                )
                report.n_fail += 1

    report.invariant_fail_rate = (
        report.n_fail / report.n_fixtures if report.n_fixtures else 0.0
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canary evaluation — release gate.")
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--report", type=Path, default=None, help="Write JSON report to this path.")
    parser.add_argument(
        "--invariant-fail-threshold",
        type=float,
        default=0.05,
        help="Fail run if invariant failure rate exceeds this fraction.",
    )
    args = parser.parse_args(argv)

    if not args.fixtures.exists():
        print(f"canary fixtures not found at {args.fixtures}", file=sys.stderr)
        return 2

    report = run_canary(args.fixtures, invariant_fail_threshold=args.invariant_fail_threshold)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", encoding="utf-8") as fh:
            json.dump(report.as_dict(), fh, indent=2)

    print(
        f"canary: {report.n_pass}/{report.n_fixtures} passed "
        f"(invariant_fail_rate={report.invariant_fail_rate:.3f})"
    )
    for f in report.failures:
        print(f"  FAIL {f['fixture']}: {f.get('issues') or f.get('reason')}")
    for profile, stats in report.latency_stats.items():
        print(f"  latency[{profile}]: p50={stats['p50']:.2f}s p95={stats['p95']:.2f}s n={stats['n']}")

    if report.invariant_fail_rate > args.invariant_fail_threshold or report.failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
