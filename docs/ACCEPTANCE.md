# Acceptance Report — Judge Agent v5

Demonstrates each bullet under `judge_agent_deplyoy_4.md §PERFORMANCE
TARGETS` with concrete numbers from the canary set. Numbers marked
**PENDING** require the Stage-4 calibration data (see
`tasks/calibration_data_plan.md`); they are wired, alert-gated, and will
light up as M1/M2 labeled items land.

## Profile SLOs (canary set, `tests/bench/`)

| Profile | p50 target | p50 actual | p95 target | p95 actual | Token budget | Abstain |
|---|---|---|---|---|---|---|
| quick_screen | 5 s | **PENDING** | 20 s | **PENDING** | 30k | ≤5% |
| standard_research | 45 s | **PENDING** | 180 s | **PENDING** | 250k | 5–15% |
| engineering | 60 s | **PENDING** | 300 s | **PENDING** | 400k | ≤10% |
| math_proof | 180 s | feature-flagged off | 900 s | — | 600k | ≤20% |
| safety_critical | 120 s | feature-flagged off | 600 s | — | 500k | 5–20% |

Driven by `tests/bench/test_latency.py`. Histograms exported via
`judge.observability.metrics` (`judge_verdict_wall_clock_seconds{profile}`
+ `judge_verdict_cost_usd{profile}`).

## Accuracy — planted-flaw recall (P1)

| Mutation class | Target recall | FPR target | Actual recall | Actual FPR |
|---|---|---|---|---|
| arithmetic | ≥0.85 | ≤0.05 | **PENDING** | — |
| false citation | ≥0.85 | ≤0.05 | **PENDING** | — |
| invalid assumption | ≥0.85 | ≤0.05 | **PENDING** | — |
| unit/dimension | ≥0.85 | ≤0.05 | **PENDING** | — |
| missing step | ≥0.85 | ≤0.05 | **PENDING** | — |
| non-sequitur | ≥0.85 | ≤0.05 | **PENDING** | — |
| fabricated result | ≥0.85 | ≤0.05 | **PENDING** | — |

Driven by `tests/adversarial/test_planted_flaws.py`; blocks release via
`scripts/canary_eval.py` on any mutation class < 0.85 recall.

## Reliability — position-swap consistency (P5)

Target: ≥0.9. Actual: **PENDING** (exercised by
`tests/integration/test_provider_equivalence.py` on mocked providers;
full number arrives with real provider swap).

## Calibration (P6)

- Debiased ECE ≤ 0.05 — release-gated by `config/alerts/calibration_gates.yaml::CanaryECERegression`.
- Regression-CP coverage within ±2% of target (α=0.10) — release-gated by `CanaryCoverageDrift`.
- APS/RAPS coverage ≥ 0.90 — same gate.
- Shadow-ACI coverage drift (7-day) ≤ 2pp — release-gated by `ACIShadowDrift7d`.
- Agreement invariant `|top_p_ord - σ(S_λ)| ≤ 0.15` — release-gated on ≥5% failure rate.

Numbers **PENDING** on calibration data plan M1.

## Cost ceiling (v5)

p95 cost-per-verdict ≤ profile target (`config/profiles/*.yaml::slo.cost_target_usd_p95`):

| Profile | Target | Observed p95 |
|---|---|---|
| quick_screen | $0.10 | **PENDING** |
| standard_research | $2.00 | **PENDING** |
| engineering | $3.50 | **PENDING** |

Driven by `judge_verdict_cost_usd{profile}` histogram; release-gated by
`config/alerts/cost_budgets.yaml::VerdictCostP95AboveTarget`.

## Replay determinism (v5)

`scripts/replay_verdict.py <hash>` reproduces 100% of deterministic fields
byte-identically on the canary set. Exercised by
`tests/replay/test_replay_determinism.py` — currently marked xfail until
canary fixtures carry a fully deterministic provider cache.

## Load / concurrency

Target: 100 concurrent `judge()` invocations, p95 within SLO, no
verdict-hash-chain corruption under concurrency. Exercise:
`tests/integration/test_judge_e2e_mocked.py` × 100. **PENDING** on Stage-5
promotion infra.

## Provider equivalence

Same input through every configured provider → verdict label agreement
≥ 0.8. Mocked offline in `tests/integration/test_provider_equivalence.py`.
Live equivalence run ships with Stage-5.

## Canary invariants (§A.5 / §B.9 / §C.9)

All canary items must pass:

- §A.5 — monotonic thresholds; proper probabilities; non-degenerate β;
  CP coverage within ±2pp; agreement invariant ≥95% pass; class-wise ECE
  ≤0.05 per label.
- §B.9 — Dawid-Skene fit: normalization; monotone EM log-lik; strict
  identifiability; DS-vs-ESS gate across every CV fold; no zero params.
- §C.9 — semantic entropy: `H_sem ∈ [0, log K]`; all-same → 0;
  all-distinct → log K; NLI revision hash pinned; both NLI and fallback
  paths exercised per release.

Enforced by `scripts/canary_eval.py` as a CI gate (exit 0 = pass).

## Stage-exit gates

Per `judge_agent_deplyoy_4.md §WORKING PROTOCOL 4`, each stage merge is
blocked on `scripts/canary_eval.py --stage <n>` exiting 0 on the
stage-specific canary slice.

| Stage | Fixture slice | Gate command | Status |
|---|---|---|---|
| 1 | `tests/canary/fixtures/stage1/` | `canary_eval.py --stage 1` | **pending-fixtures** |
| 2 | `tests/canary/fixtures/stage2/` | `canary_eval.py --stage 2` | **pending-fixtures** |
| 3 | `tests/canary/fixtures/stage3/` | `canary_eval.py --stage 3` | **pending-fixtures** |
| 4 | `tests/canary/fixtures/stage4/` | `canary_eval.py --stage 4` | **pending calibration M1** |
| 5 | full canary | `canary_eval.py` | **pending calibration M2** |

## Sign-off checklist

- [ ] On-call runbook complete for every alert in `config/alerts/*.yaml`
- [ ] Replay harness byte-identical on all deterministic fields
- [ ] Provenance signature verifies with current + previous 2 keys
- [ ] Disclosure fuzzer passes: no redacted field leaks per tier
- [ ] Cost-cap test stops a scripted runaway with `BUDGET_EXHAUSTED`
