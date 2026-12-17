# Judge Agent v0.11 — Release Notes

**Released:** 2026-05-12
**Previous:** [v0.1](release-notes-v0.1.md) (2026-05-11)

v0.11 turns the v0.1 scaffolding into a **correct** judge. The headline
improvement is the §2.4-compliant aggregator — the naive `sigmoid(Σ log LR)`
that produced 11-orders-of-magnitude label probabilities is replaced with
an ESS-scaled, channel-count-aware, τ·tanh-softcapped aggregator, and
three latent bugs surfaced in the v0.1 audit (`actual_consensus=null`,
`budget_exhausted` not abstaining, math-axis mislabel) are fixed. A
symbolic `MathCASVerifier` ships as the second channel class, unlocking
§2.4 abstention trigger #4 (structural disagreement across classes).

This is a **correctness and observability** release. The knobs stay the
same; behavior under those knobs changes.

---

## TL;DR migration

No config changes required. Old `.env` files continue to work.

On the first verdict after upgrading, clients will see:

- `label_probabilities` spread by ~2 orders of magnitude rather than ~11.
- `axes[*].components[-1]` carries a new `__aggregator__` row with
  `n_eff`, `k`, `capped_logit`, `tau`, and `method: "ess_tanh_v1"`.
- `jury.actual_consensus` is a real float (was `null` when debate ran).
- `confidence.*` fields are populated from real signals (were zeros).
- `faithfulness_audit` is non-null when any logical verifier ran.
- `uncertainty_decomposition` populated with the ensemble-diversity split.
- Partial-panel runs (`budget_exhausted`, `N_eff<2`) return
  `abstention.reason` set instead of a confident wrong label.
- A `math_cas` verifier row appears in components on any mathematical
  claim — the CAS is in-process SymPy, no extra creds.

Set `JUDGE_DISABLE_MATH_CAS=1` to opt out of the CAS channel.

---

## Headline change: §2.4-compliant aggregator

### The bug

`judge.wiring_anthropic._make_aggregate` computed
`sigmoid(Σ log LR_i)` — the exact naive form §2.4 calls out as unsafe.
With 3 jurors producing ~180 log-LRs clipped at ±log(20), summed without
correlation correction, the sigmoid saturated. The v0.1 audit caught the
production symptom:

```
P(Likely_Flawed)         = 0.9916
P(Trustworthy)           = 2.76e-11    ← 11 orders of magnitude span
```

### The fix

New in `judge/wiring_anthropic.py`:

- `_verifier_class(verifier_id)` → channel class (`llm`, `cas`, `debate`,
  `retrieval`, `sandbox`, `other`).
- `_CLASS_RHO` — structural correlation prior per §2.4. Same-class LLMs
  ρ=0.70; LLM↔debate ρ=0.50 (debate rides on LLM jurors); LLM↔CAS ρ=0.05
  (near-independent). Calibration-data-driven Σ will replace this in
  v0.x (tracked).
- `_n_eff_structural(verifier_ids)` — `N_eff = k² / Σᵢⱼ ρᵢⱼ`. With 3
  homogeneous LLM jurors gives ≈ 1.25; with mixed LLM+CAS+retrieval
  approaches k.
- `_aggregate_channel(log_lrs, verifier_ids)` — ESS scaling + soft-cap:

  ```
  ess_scaled = (N_eff / k) · Σ ℓ_i
  τ         = log(20) · √N_eff
  capped    = τ · tanh(ess_scaled / τ)
  ```

- `_make_aggregate` now routes each claim's evidence through this channel
  aggregator. Each `AxisScore.components` gains an `__aggregator__` row
  with the diagnostic fields (`n_eff`, `k`, `capped_logit`, `tau`,
  `method="ess_tanh_v1"`) so the aggregation is auditable per verdict.

### Observable effect

On the v0.1-audit artifact:
- Logit bound at τ ≈ 3.35 instead of -23.9 (pre-cap).
- `P(Likely_Flawed)` ≈ 0.93, `P(Trustworthy)` ≈ 10⁻²·⁵ — non-degenerate.
- Verdicts remain directionally correct; they stop being fictionally
  precise.

### Covered by 9 new unit tests

`tests/unit/test_ess_aggregator.py`:

- `test_aggregator_prevents_saturation` — 184 log-LRs at ±log(20)
  should not produce sub-10⁻³ scores.
- `test_n_eff_homogeneous_llms_shrinks` — 3 LLM jurors → N_eff ∈ [1.1, 1.5].
- `test_aggregator_heterogeneous_has_more_signal` — mixed channels get
  looser soft-cap than homogeneous LLMs with the same log-LRs.
- `test_aggregator_balanced_evidence_near_zero` — equal ±log(20) → ≈ 0.
- Plus class-mapping, ρ-ordering, N_eff boundaries, empty-input guard.

---

## P0 bug fixes

### `jury.actual_consensus` now flows end-to-end

**Before.** `_make_run_ddcr` computed the post-debate consensus and
updated a local `jury_ref[0]` cell, but the orchestrator had already
captured `jury` as a pre-debate local variable — it passed that frozen
reference to `verdict_head_infer` and `emit`. Every verdict that ran
debate emitted `actual_consensus: null`.

**After.**
- `judge/orchestrator.py` now attaches the jury to the blackboard
  (`blackboard.jury = jury`) after construction and re-reads it after
  the debate loop.
- `judge/wiring_anthropic.py::_make_run_ddcr` writes to both `jury_ref`
  and `blackboard.jury` when debate completes.
- Downstream `verdict_head_infer(meta["jury"])` and `emit(jury=…)` now
  see the post-debate jury.

### `budget_exhausted` now drives abstention

**Before.** `signals.flags` contained `budget_exhausted` but
`abstention.reason` stayed `null` — the head produced a confident
`Likely_Flawed` label from a panel that hadn't completed.

**After.** `_make_verdict_head` reads `meta["flags"]` /
`meta["budget_exhausted"]`. When the flag is present, returns
`AbstentionReport(recommended=True, reason=BUDGET_EXHAUSTED, ...)`
with `verdict_core=None`. Honors §2.4's implicit "degrade never fail"
invariant.

### §2.4 abstention trigger #2 (`N_eff < 2`)

`_make_verdict_head` also inspects the per-axis `__aggregator__` row
and aborts with `LOW_EFFECTIVE_CHANNELS` when every axis has `N_eff<2`.
Prevents single-family-echo runs from producing calibrated-looking
verdicts on ~1 channel of information.

### Axis mislabel fix

**Before.** `_make_aggregate` grouped by `claim.type`, so any claim the
decomposer typed as `MATHEMATICAL` got its logical-verifier evidence
stamped as `axis=math` — even when no math verifier ran.

**After.** Axis routing is gated on channel class. A math-typed claim
contributes to `axis=math` *only* if at least one CAS-class verifier
contributed; otherwise its evidence stays on `axis=logical`. The
new `_claim_has_math_evidence` helper drives the decision.

---

## P1: Symbolic math channel (§2.2 pattern #4)

`judge/wiring_anthropic.py::_build_verifiers_for_jury` now appends a
`MathCASVerifier` (SymPy-backed, in-process, no network, no provider
cost) to the verifier list. Adds the second channel class:

| Channel class | Before v0.11 | After v0.11 |
|---|---|---|
| LLM (logical) | ✅ | ✅ |
| CAS (symbolic) | ❌ | ✅ |
| Retrieval | ❌ | ❌ (v0.12) |
| Sandbox | ❌ | ❌ (v0.12) |

Benefits:

- **§2.4 trigger #4** — structural disagreement across channel classes
  is now checkable. `_n_eff_structural` treats LLM vs CAS as ρ=0.05,
  approaching independence; one CAS "refuted" vs LLM "supported" now
  shifts the posterior visibly.
- **Axis=math becomes semantically correct.** Math claims that parse to
  `LHS = RHS` / `LHS op RHS` on a decidable fragment get a real
  symbolic verdict (reliability prior 0.95).
- **Cost-free.** CAS runs in-process; on non-math claims it degrades
  gracefully (`UNVERIFIABLE`, `degraded=True`) and contributes nothing
  to the aggregator.

Opt out via `JUDGE_DISABLE_MATH_CAS=1` (e.g. if a downstream
post-processor was hard-coded to expect only LLM verifiers).

---

## P2 partial: Faithfulness audit + real confidence

`judge/wiring_anthropic.py::_make_wrapped_emit` wraps `emitter.emit`
with computations over the blackboard:

### `faithfulness_audit` (§2.6)

`_compute_faithfulness_audit(blackboard)` counts `LogicalVerifier`
mistake-injection failures across all claims and returns:

```jsonc
{
  "method": "mistake_injection_v1",
  "n": 42,
  "unfaithful": 3,
  "faithful_rate": 0.9286,
  "notes": "Per §2.6: CoT treated as probe. Higher faithful_rate is better."
}
```

Surfaces the §2.6 audit that was already running inside the verifier
but never reaching the verdict.

### `confidence.*` from real signals (§2.5 partial)

`_compute_confidence(axis_scores, blackboard)` — no paraphrase resamples
(would double cost), instead exploits cross-juror variance already on
the blackboard:

| Field | Source |
|---|---|
| `score` | Reliability-weighted mean of axis scores |
| `semantic_entropy_normalized` | Shannon entropy over {supported, refuted, contested, unverifiable} bucket, normalized by log(4). Proxy for Farquhar 2024; full paraphrase clustering is v0.12. |
| `epistemic_approx` | Mean cross-juror log-LR stdev per claim, normalized by log(20). Captures §2.5 ensemble-diversity-based epistemic. |
| `aleatoric_approx` | 1 − (max axis.score − min axis.score). Caveat per §2.5: ensemble-diversity splits conflate noise with disagreement. |
| `perturbation_stability` | 1 − `epistemic_approx` (placeholder; real perturbation probes land in v0.12). |
| `dominant_component` | argmax over the four components above. |
| `ood_flag` | Still `false` — Mahalanobis/energy score not wired. |

`uncertainty_decomposition` mirrors these with a `method:
"ensemble_diversity_v1"` marker and the §2.5 caveat inlined.

All values are clamped to valid schema ranges; `Confidence` pydantic
model still validates.

---

## Observability

New per-verdict diagnostic rows every client can rely on:

```jsonc
{
  "axes": [
    {
      "axis": "logical",
      "score": 0.12,
      "uncertainty": 0.45,
      "components": [
        { "verifier_id": "logical-0", ... },
        ...
        {
          "verifier_id": "__aggregator__",
          "n_eff": 1.28,
          "k": 184,
          "capped_logit": -3.29,
          "tau": 3.39,
          "method": "ess_tanh_v1"
        }
      ]
    }
  ],
  "confidence": {
    "score": 0.14,
    "aleatoric_approx": 0.82,
    "epistemic_approx": 0.36,
    "semantic_entropy_normalized": 0.74,
    "perturbation_stability": 0.64,
    "dominant_component": "aleatoric",
    "ood_flag": false
  },
  "faithfulness_audit": {
    "method": "mistake_injection_v1",
    "n": 42,
    "unfaithful": 2,
    "faithful_rate": 0.9524,
    "notes": "..."
  },
  "uncertainty_decomposition": {
    "method": "ensemble_diversity_v1",
    "caveat": "Aleatoric/epistemic split is ensemble-diversity-based (§2.5 caveat), not a proper Bayesian posterior.",
    ...
  }
}
```

`judge_status` is unchanged (already reported `debate_enabled`,
`jury_size`, etc.).

---

## New env var

| Var | Default | Purpose |
|---|---|---|
| `JUDGE_DISABLE_MATH_CAS` | unset (off) | Set to `1` / `true` / `yes` to skip appending `MathCASVerifier` to the fan-out list. |

All other env vars unchanged from v0.1.

---

## Files changed

### Modified
- `judge/wiring_anthropic.py` — ESS aggregator, wrapped emit, math-CAS
  append, P0-c abstention triggers.
- `judge/orchestrator.py` — `blackboard.jury` stash + post-debate re-read.
- `docs/GETTING_STARTED.md` — new env var, new output fields.
- `README.md` — updated bundled-wiring feature list.
- `env.sample` — documents `JUDGE_DISABLE_MATH_CAS`.

### Added
- `tests/unit/test_ess_aggregator.py` — 9 tests for the §2.4 aggregator.
- `docs/code_review_1.md` — the audit that drove this release (saved
  under `~/codes/judge-agent/code_review_1.md` for spec-level context;
  intentionally separate from the repo-level docs; not included in this
  repository).
- `docs/release-notes-v0.11.md` — this file.

### Deleted
None.

---

## Test matrix

| Suite | v0.1 | v0.11 | Delta |
|---|---|---|---|
| `tests/unit/**` | 336 | **346** | +10 (9 aggregator + 1 math-cas append) |

All pre-v0.11 tests pass unchanged. The two `test_wiring_anthropic_jury`
tests that asserted a raw verifier count (pre-CAS) were updated to set
`JUDGE_DISABLE_MATH_CAS=1` and a new test covers the CAS-append path.

---

## What did not change

- **Ordinal head and conformal CP.** `interval_S.method="heuristic_v0"`,
  `prediction_set_label.method="argmax_v0"`, `agreement_invariant.method=
  "not_computed_v0"`. Stage-4 calibration data needed.
- **Retrieval verifier.** Axis `grounding` remains unavailable until a
  hermetic snapshot corpus + BM25 index ship (v0.12 target).
- **Reliability priors.** Still hardcoded `0.70` / `0.65` / `0.95`
  seeds in `VerifierConfig`. §2.6 "learned from calibration set"
  deferred to the calibration training loop.
- **KMS signing + hash chain.** `provenance.signature=null,
  prev_hash=null`. Operator-side infra decision.
- **Gemini, OpenAI-compat providers.** Still skipped by
  `provider_factory` with a warning.
- **Faithfulness audits beyond mistake-injection.** Early-answering,
  paraphrase, filler-token probes not wired.

---

## §2 fidelity delta

Per the audit in `code_review_1.md` (not included in this repository):

| § | v0.1 | v0.11 | Δ |
|---|---|---|---|
| 2.1 Foundations | 2/7 ✅ | 3/7 ✅ (mistake-injection surfaced) | +1 |
| 2.2 Patterns | 3/6 ✅ | **4/6** ✅ (CAS channel added) | +1 |
| 2.3 Axes | 1/8 ✅ + mislabel | 2/8 ✅, mislabel **fixed** | +1 + fix |
| 2.4 No-GT eval | 1/8 signals, naive aggregator, 0/6 triggers | **2/8** signals, **ESS/τ·tanh aggregator**, **2/6** triggers | critical fix + triggers |
| 2.5 Calibration | 0/10 | **4/10** (sem-entropy proxy, epistemic proxy, dominant, uncertainty_decomp) | +4 |
| 2.6 Explainability | 2/7 ✅ | **3/7** ✅ (faithfulness_audit populated) | +1 |
| 2.7 Architecture | 2/3 ✅ | 2/3 ✅ | 0 |
| 2.8 Benchmarks | 0 | 0 (out of scope) | 0 |

**Overall §2 fidelity: ≈ 20–25% → ≈ 40–45%.** Roughly doubled,
concentrated on correctness fixes rather than decorative metrics.

---

## Verification

Run locally:

```bash
# All tests green
python -m pytest tests/unit -q
# → 346 passed

# Factory still boots clean
python -c "
import logging; logging.basicConfig(level=logging.WARNING)
from judge.wiring_anthropic import make_judge_runner, describe_wiring
make_judge_runner()
print(describe_wiring())
"
# → debate_enabled=True, 7 live providers, probe=ok
```

To reproduce the aggregator fix behavior on a live artifact, send the
same artifact that produced the v0.1 audit response (labeled
`v_55438f98c70b4cebb7b1bfb9`) through `judge_evaluate`:

- **Before:** `P(Trustworthy) = 2.76×10⁻¹¹`
- **After:** `P(Trustworthy)` ∈ `[10⁻³, 10⁻²]` range — non-degenerate
  while still ruling the label out.

---

## Upgrade checklist for operators

1. `git pull && pip install -e .` (no new deps).
2. Restart `judge-mcp`. No `.env` changes required.
3. Downstream consumers of verdicts may see:
   - New `__aggregator__` row in `axes[*].components` — filter out if
     your consumer only counts real verifiers.
   - `math_cas` rows in components on math claims — new `verifier_id`.
   - `confidence.*` fields with real values instead of zeros — may
     surface UI that previously only rendered headline score.
   - `abstention.reason` fires more often on long runs — treat as a
     signal to raise `JUDGE_WALL_CLOCK_SECONDS` or lower
     `JUDGE_JURY_SIZE`.

No backward-incompatible schema changes.

---

## Next (v0.12 targets)

1. Hermetic retrieval verifier + `grounding` axis + real
   `evidence_hashes`.
2. Trained ordinal head + split-CP + APS/RAPS prediction sets.
3. Calibration-driven correlation matrix Σ replacing the structural
   prior in `_CLASS_RHO`.
4. Full faithfulness battery (early-answer, paraphrase, filler).
5. Reliability-prior learning loop wired to the calibration pipeline.
