# Acceptance Report — Judge Agent

Lists the judge's performance targets with concrete numbers from the
canary set. Numbers marked **PENDING** require labelled calibration data;
they are wired and alert-gated, and will be filled in once that data
exists.

## Profile SLOs (canary set, `tests/bench/`)

| Profile | p50 target | p50 actual | p95 target | p95 actual | Token budget | Abstain |
|---|---|---|---|---|---|---|
| quick_screen | 5 s | **PENDING** | 20 s | **PENDING** | 30k | ≤5% |
| standard_research | 45 s | **PENDING** | 180 s | **PENDING** | 250k | 5–15% |
| engineering | 60 s | **PENDING** | 300 s | **PENDING** | 400k | ≤10% |
| math_proof | 180 s | feature-flagged off | 900 s | — | 600k | ≤20% |
| safety_critical | 120 s | feature-flagged off | 600 s | — | 500k | 5–20% |

Driven by `tests/bench/test_latency.py`. Histograms exported via
`judge.observability.metrics` (`judge_verdict_latency_seconds{profile}`
+ `judge_verdict_cost_usd{profile,tenant_id}`).

## Accuracy — planted-flaw recall

| Mutation class | Target recall | FPR target | Actual recall | Actual FPR |
|---|---|---|---|---|
| arithmetic | ≥0.85 | ≤0.05 | **PENDING** | — |
| false citation | ≥0.85 | ≤0.05 | **PENDING** | — |
| invalid assumption | ≥0.85 | ≤0.05 | **PENDING** | — |
| unit/dimension | ≥0.85 | ≤0.05 | **PENDING** | — |
| missing step | ≥0.85 | ≤0.05 | **PENDING** | — |
| non-sequitur | ≥0.85 | ≤0.05 | **PENDING** | — |
| fabricated result | ≥0.85 | ≤0.05 | **PENDING** | — |

Target asserted in `tests/adversarial/test_planted_flaws.py`, which
currently runs a seed fixture manifest against a stub detector; real
per-class recall needs labelled data.

## Reliability — position-swap consistency

Target: ≥0.9. Actual: **PENDING** (exercised by
`tests/integration/test_provider_equivalence.py` on mocked providers;
full number arrives with real provider swap).

## Calibration

- Debiased ECE ≤ 0.05 — release-gated by `config/alerts/calibration_gates.yaml::CanaryECERegression`.
- Regression-CP coverage within ±2% of target (α=0.10) — release-gated by `CanaryCoverageDrift`.
- APS/RAPS coverage ≥ 0.90 — same gate.
- Shadow-ACI coverage drift (7-day) ≤ 2pp — release-gated by `ACIShadowDrift7d`.
- Agreement invariant `|top_p_ord - σ(S_λ)| ≤ 0.15` — release-gated on ≥5% failure rate.

Numbers **PENDING** on labelled calibration data.

## Cost ceiling

p95 cost-per-verdict ≤ profile target (`config/profiles/*.yaml::slo.cost_target_usd_p95`):

| Profile | Target | Observed p95 |
|---|---|---|
| quick_screen | $0.10 | **PENDING** |
| standard_research | $2.00 | **PENDING** |
| engineering | $3.50 | **PENDING** |

Driven by `judge_verdict_cost_usd{profile}` histogram; release-gated by
`config/alerts/cost_budgets.yaml::VerdictCostP95AboveTarget`.

## Replay determinism

`scripts/replay_verdict.py <hash>` reproduces 100% of deterministic fields
byte-identically on the canary set (target). Exercised by
`tests/replay/test_replay_determinism.py`, which currently drives the
`byte_diff()` harness over a synthesized audit record rather than a full
`judge()` replay run.

## Load / concurrency

Target: 100 concurrent `judge()` invocations, p95 within SLO, no
verdict-hash-chain corruption under concurrency. Exercise:
`tests/integration/test_judge_e2e_mocked.py` × 100. **PENDING** on
staging load-test infrastructure.

## Provider equivalence

Same input through every configured provider → verdict label agreement
≥ 0.8. Mocked offline in `tests/integration/test_provider_equivalence.py`.
No live equivalence run yet.

## Canary invariants (A.5 / B.9 / C.9)

These IDs prefix the invariant-failure strings emitted by the calibration
release gate (`judge/calibration/trainer.py::validate_release_gates`,
e.g. `A.5.6: class_wise_ECE ...`). All canary items must pass:

- A.5 (ordinal head) — monotonic thresholds; proper probabilities; non-degenerate β;
  CP coverage within ±2pp; agreement invariant ≥95% pass; class-wise ECE
  ≤0.05 per label.
- B.9 (Dawid-Skene) — Dawid-Skene fit: normalization; monotone EM log-lik; strict
  identifiability; DS-vs-ESS gate across every CV fold; no zero params.
- C.9 (semantic entropy) — `H_sem ∈ [0, log K]`; all-same → 0;
  all-distinct → log K; NLI revision hash pinned; both NLI and fallback
  paths exercised per release.

Enforced by `scripts/canary_eval.py` as a CI gate (exit 0 = pass).

## Sign-off checklist

- [ ] On-call runbook complete for every alert in `config/alerts/*.yaml`
- [ ] Replay harness byte-identical on all deterministic fields
- [ ] Provenance signature verifies with current + previous 2 keys
- [ ] Disclosure fuzzer passes: no redacted field leaks per tier
- [ ] Cost-cap test stops a scripted runaway with `BUDGET_EXHAUSTED`
