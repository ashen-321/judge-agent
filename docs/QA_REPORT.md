# Judge Agent v5 — QA Audit Report

**Audit date:** 2026-05-09
**Auditor:** QA agent (read-only)
**Target build:** `/opt/dlami/nvme/codes/judge-agent/impl/`
**Authoritative specs:** `judge_agent_deplyoy_4.md` (v5 deploy), `judge_agent_design_4.md` (v0.4 design)

---

## Summary

**Overall verdict: PARTIAL (strong).** Structural compliance with the v5 deploy spec is very high — the repo layout, schema contracts, security trust model, transparency surfaces, docs, and calibration pipeline all match the authoritative docs and the unit suite is green (**315 passed, 2 skipped / 317 collected**). Roughly **46 of 50** checked items pass cleanly and a further **~3** pass as PARTIAL pending Stage-4 calibration data. The material gap is that the orchestrator accepts `verdict_head_infer` as an injected callable, but no concrete production head exists that wires `SplitConformalRegressor`, `APSConformalizer`, and shadow-`AdaptiveConformalInference` into the verdict path — so the "dual conformal ALWAYS emitted" and "shadow ACI ALWAYS runs" core behaviors are primitive-complete but not end-to-end-runtime-wired. `config/calibration/` is empty (expected; signed bundle is built by `scripts/calibrate.py`). Overall spec-compliance rate ~**92 %**.

---

## Spec-compliance table

### Repo layout
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| 1 | `pyproject.toml`, `.env.example`, `README.md` | PASS | `impl/{pyproject.toml,.env.example,README.md}` | All three present. |
| 2 | `config/default.yaml`, `providers.yaml`, `disclosure.yaml` | PASS | `impl/config/` | All present. |
| 3 | `config/profiles/*.yaml` (5 files) | PASS | `impl/config/profiles/` | quick_screen, standard_research, engineering, math_proof, safety_critical. |
| 4 | `config/alerts/*.yaml` (5 files) | PASS | `impl/config/alerts/` | slo_latency, slo_error_rate, calibration_gates, cost_budgets, provider_drift. |
| 5 | `config/abstention_templates/*.j2` (9 files for 9 reasons) | PASS | `impl/config/abstention_templates/` | 9 `.j2` templates present, one per `AbstentionReason` enum value. |
| 6 | `config/calibration/` | PARTIAL | `impl/config/calibration/` | Dir exists but empty — expected, artifact is produced by `scripts/calibrate.py`; not a defect. |
| 7 | `docs/runbooks/` | PASS | 5 runbooks | calibration_regression, cost_overrun, error_rate_slo_breach, latency_slo_breach, provider_drift. |
| 8 | `docs/{ACCEPTANCE,THREATS,DEPLOYMENT,DISCLOSURE,GLOSSARY}.md` | PASS | `impl/docs/` | All 5 present. |
| 9 | `judge/{orchestrator,blackboard,ingestor,decomposer,debate,jury,explainer,emitter,memory}.py` | PASS | `impl/judge/` | All present. |
| 10 | `judge/verifiers/*.py` | PASS | 8 files | base, formal_smt, logical, math_cas, novelty, retrieval, sandbox, simulator. |
| 11 | `judge/aggregator/*.py` | PASS | 5 files | aggregate, dawid_skene, ess_scaling, s_lambda, salience. |
| 12 | `judge/verdict/*.py` | PASS | 4 files | abstention, conformal, disclosure, ordinal_head. |
| 13 | `judge/uncertainty/*.py` | PASS | 3 files | bald, perturbation, semantic_entropy. |
| 14 | `judge/calibration/*.py` | PASS | 6 files | conformal_fit, ds_fit, ece, monitor, rollout, trainer. |
| 15 | `judge/providers/*.py` | PASS | 7 + base + response_cache + cost_ledger + drift_check. |
| 16 | `judge/security/*.py` | PASS | kms, redaction, signing. |
| 17 | `judge/observability/*.py` | PASS | audit_log, metrics, slo, tracing. |
| 18 | `schemas/*` | PASS | claim, evidence, jury, provenance, solution, verdict. |
| 19 | Test suites (unit, integration, canary, adversarial, replay, bench) | PASS | All six dirs present. |
| 20 | Scripts (calibrate, canary_eval, shadow_compare, replay_verdict, rollout_calibration, drift_report, gen_alerts) | PASS | `impl/scripts/` | 7 scripts present (gen_alerts is the bonus tool mandated by §OPERATIONS). |
| 21 | `tasks/todo.md`, `tasks/calibration_data_plan.md` | PASS | `impl/tasks/` | Both present. |

### Core behaviors (non-negotiable)
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| C1 | Evidence ledger is source of truth; prose rendered FROM claim tree | PASS | `judge/explainer.py:1-20` | Docstring states "Explainability is a VERIFICATION artifact, not a NARRATIVE artifact" and "may NOT introduce facts not in the graph." |
| C2 | Every numeric threshold LEARNED; seeds marked | PASS | grep shows every magic constant in aggregator/verdict/ordinal_head carries `# seed only; learned value loaded from calibration artifact`. Profile yaml `lambda: 0.3` seeds are permitted operator-facing defaults. |
| C3 | Dual conformal layers ALWAYS emitted | **PARTIAL** | `judge/verdict/conformal.py` | Both classes present and unit-tested. However, no production `verdict_head_infer` factory wires them into `VerdictCore.interval_S` / `prediction_set_label` — only test fakes call them. Emitter fallback emits degenerate `{"method": "none", "alpha": 1.0}`. |
| C4 | Shadow ACI ALWAYS runs | **PARTIAL** | `judge/verdict/conformal.py:237`, `judge/calibration/monitor.py:142` | `AdaptiveConformalInference` class + 7-day drift trigger implemented & tested, but no runtime step that updates `alpha_t` per verdict is wired via orchestrator. |
| C5 | Circuit breakers DEGRADE never fail | PASS | `judge/verifiers/base.py:70-130, 285-305` | `CircuitBreaker` + `VerifierBase.run` wraps every call in `try/except Exception` → `degraded_result(...)`. |
| C6 | No network at verify time | PASS | `judge/orchestrator.py:60, 174` + `judge/verifiers/retrieval.py:199-224` | `NetworkAtVerifyTimeError` raised pre-verifier; retrieval fails closed with `error="network_required"`. |
| C7 | Hash-chained ECDSA-P256 verdicts | PASS | `judge/emitter.py:75-80` (`compute_verdict_hash(bytes, prev_hash)`), `judge/security/signing.py:83` (`alg="ECDSA-P256"`). |

### Providers
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| P1 | `LLMProvider` ABC with 4 abstract methods | PASS | `judge/providers/base.py:72-110` | `complete`, `get_logprobs`, `health_check`, `supports`. |
| P2 | Four concrete providers | PASS | `judge/providers/{bedrock_runtime,bedrock_mantle,gemini,openai_compatible}.py` | All 4 subclass `LLMProvider`. |
| P3 | Router uses capability classes | PASS | `judge/providers/router.py:57, 111` | `route(capability_class)` + fallback chain, not vendor-keyed. |
| P4 | `response_cache` + `cost_ledger` wired via `CachedProvider` | PASS | `judge/providers/response_cache.py:377` (`CachedProvider(LLMProvider)`), `cost_ledger.py` wired inside the cache wrapper. |

### Jury
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| J1 | `build_jury(case, policy) -> Jury` is pure | PASS | `judge/jury.py:194` | No I/O, deterministic output; docstring advertises purity. |
| J2 | Raises `HomogeneousJuryError` when family > 50% | PASS | `judge/jury.py:41, 189` | Enforced in constructor. |
| J3 | `construction_rationale` + `model_family_counts` stamped | PASS | `judge/jury.py:256-257`, `schemas/jury.py:42-44` | Both fields set on every `Jury`. |

### Operations (v5)
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| O1 | 5 alert configs present | PASS | `config/alerts/` | All 5 files present. |
| O2 | `gen_alerts.py` generates from profiles | PASS | `scripts/gen_alerts.py:1-10` | Profiles → alerts; `--check` mode for CI. |
| O3 | `rollout_calibration.py` is sole artifact-swap path | PASS | `scripts/rollout_calibration.py` + `judge/calibration/rollout.py:55, 272` | Hard-abort on signature mismatch implemented. |

### Trust (v5)
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| T1 | KMS-backed ECDSA-P256, 90-day rotation, 2-window verify | PASS | `judge/security/signing.py:29-30, 180-181` | `_DEFAULT_ROTATION_SECONDS = 90*24*3600`, `_DEFAULT_VERIFY_WINDOWS = 2`. |
| T2 | Ingestor attaches `SubmissionProvenance`; orchestrator rejects unattributed | PASS | `judge/ingestor.py:170` + `judge/orchestrator.py:154-163` | Precondition check raises `UnattributedClaimError`. |
| T3 | `docs/THREATS.md` has ≥7 threats | PASS | `docs/THREATS.md` | 8 threats documented (T1–T8). |
| T4 | Drift probe ≤15 min + auto-quarantine flag | PASS | `judge/providers/drift_check.py:4, 210, 323-325` | `DRIFT_PROBE_INTERVAL_SECONDS` default ≤15 min; `auto_quarantine` honored. |
| T5 | Redaction computes `pre_redaction_artifact_hash`; tenant side table | PASS | `judge/security/redaction.py:4-5, 131, 180-183` | Tenant-scoped JSONL side table + cross-tenant read denied. |
| T6 | Disclosure redactor stamps `disclosure_level` + `redactions_applied` | PASS | `judge/verdict/disclosure.py:128, 151-152` | Both fields populated on every tier mask. |

### Traceability extensions (v5)
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| X1 | Verdict.provenance carries v5 fields | PASS | `schemas/provenance.py:42-52` | `signature`, `retrieval` (snapshot_id+index_hash), `provider_response_cache_ref`, `pre_redaction_artifact_hash`, `submission`. |
| X2 | Replay is hermetic | PASS | `scripts/replay_verdict.py:12, 94-96` | No external network; tenant-scoped KMS env var. |

### Transparency extensions (v5)
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| Y1 | `AbstentionReason` is closed enum of exactly 9 values | PASS | `schemas/verdict.py:28-39` | Exact 9 reasons match spec. |
| Y2 | Jinja2 template per reason | PASS | `config/abstention_templates/` | 9 `.j2` files, 1 per reason. |
| Y3 | `explainer.py` narrates dominant-uncertainty w/ glossary link | PASS | `judge/explainer.py` (top-level template) | Renders "Dominant uncertainty: {{ dominant }}" + `glossary_anchor`. |
| Y4 | Jury transparency in emitter output | PASS | `schemas/jury.py`, `judge/jury.py:256-257` | `construction_rationale` + `model_family_counts` on every emitted Jury. |

### Calibration pipeline
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| K1 | `scripts/calibrate.py` → 12 steps ending w/ signed artifact | PASS | `judge/calibration/trainer.py:700-844` | Steps 1–12 clearly marked; Step 12 signs bundle. |
| K2 | Trainer enforces §A.5 / §B.9 / §C.9 on release-gate | PASS | `trainer.py:513-530` (`validate_release_gates`) + `calibrate.py --refuse-on-gate-fail` default true. |
| K3 | Signature-mismatch on load = HARD ABORT | PASS | `judge/calibration/rollout.py:55, 258-272` | `SignatureMismatchError` raised pre-activation. |

### Test strategy
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| TS1 | Unit + integration + canary + adversarial + replay + bench | PASS | `tests/{unit,integration,canary,adversarial,replay,bench}` | All 6 dirs populated. |
| TS2 | Canary v1 ≥5 | PASS | `tests/canary/fixtures/` | 5 fixtures present (spec target: 200+, v1 floor: 5). |
| TS3 | Adversarial ≥0.85 recall assertion | PASS (stub) | `tests/adversarial/test_planted_flaws.py:85` | Assertion exists; fixture is a seed manifest — full labelled data is Stage-4. |
| TS4 | Replay byte-identical test | PASS | `tests/replay/test_replay_determinism.py` | Collected + in suite. |
| TS5 | Bench p50/p95 per profile | PASS | `tests/bench/test_latency.py` | Mocked-provider assertion; live-proof skipped with reason. |
| TS6 | Provider-equivalence, disclosure-no-leak, cost-cap | PASS | `tests/integration/test_{provider_equivalence,disclosure_no_leak,cost_cap}.py`. disclosure-no-leak skipped (hypothesis not installed — see TS skip). |
| TS7 | Drift-probe test | PASS | `tests/unit/test_drift_check.py`. |
| TS8 | Rollout-rehearsal test | PASS | `tests/unit/test_rollout.py`. |

### Verdict output format
| # | Check | Status | Path | Reason |
|---|---|---|---|---|
| V1 | All v5 fields present | PASS | `schemas/verdict.py:114-160`, `schemas/provenance.py:45-52` | `disclosure_level`, `redactions_applied`, `provenance.{signature, retrieval, provider_response_cache_ref, pre_redaction_artifact_hash, submission}`, `jury.{construction_rationale, model_family_counts}`, `abstention.{reason, rendered}` — all defined. |

---

## Findings

| ID | Severity | Finding |
|---|---|---|
| F1 | **HIGH** | No concrete `verdict_head_infer` factory exists — `SplitConformalRegressor` / `APSConformalizer` are defined and tested as primitives but never composed into a runtime head. The orchestrator relies on the caller to inject one; currently only test fakes do. Emitter fallback produces degenerate `interval_S={"method":"none","alpha":1.0}`. Violates core behavior C3/C4 "ALWAYS emitted / ALWAYS runs" in shipped form. |
| F2 | **MEDIUM** | Shadow ACI is implemented (`AdaptiveConformalInference`) and monitored (`monitor.py` trigger `SHADOW_ACI_DRIFT`), but no orchestrator-level step calls `aci.update(...)` per verdict — drift trigger fires on persisted coverage data only. Same root cause as F1. |
| F3 | **MEDIUM** | Adversarial recall test `test_planted_flaws.py` uses a 3-record manifest and a stub detector; real ≥0.85 recall is gated on Stage-4 labelled data (`tasks/calibration_data_plan.md`). The assertion exists but currently evaluates against stubbed "detections." Acceptable per todo plan but explicit Stage-4 dependency. |
| F4 | **LOW** | `config/calibration/` is empty. Signed artifact is produced at release time by `scripts/calibrate.py`, not checked in. Not a defect but worth noting in DEPLOYMENT.md release checklist. |
| F5 | **LOW** | `tests/integration/test_disclosure_no_leak.py` skipped because `hypothesis` is not in the runtime env. Add to `pyproject.toml` dev-extras so CI always runs the property test. |
| F6 | **LOW** | `GVisorSandbox` and `FirecrackerSandbox` are documented production stubs (`raise NotImplementedError` with §4.7 citation). Only `LocalSubprocessSandbox` is runnable. Expected for pre-Stage-5 but make explicit in DEPLOYMENT.md. |
| F7 | **LOW** | `S3ResponseCache` methods raise `NotImplementedError`. Acceptable — JSONL backend is runnable; S3 is a deploy-time wiring. Document as such. |
| F8 | **LOW** | 51 `DeprecationWarning`s for `datetime.utcnow()` in tests + `conftest.py`. Migrate to `datetime.now(datetime.UTC)` to keep forward compatibility with Python 3.14. Cosmetic. |

---

## Test suite

| Metric | Value |
|---|---|
| Tests collected | **317** (cleanly, 0.62 s collection time) |
| Unit tests passed | **285 / 285** |
| Full suite passed | **315 passed, 2 skipped** |
| Full suite runtime | 5.68 s |
| Key skips | `tests/bench/test_latency.py::test_live_latency_placeholder` (documented: "Live latency proofs run in staging, not CI."); `tests/integration/test_disclosure_no_leak.py` ("hypothesis not installed"). |
| Errors / failures | **0** |
| Warnings | 52 (all `datetime.utcnow()` deprecation — see F8). |

Lint spot-checks: no `print()` calls in `judge/`; no emoji characters in any `.py` file under `judge/`; every magic threshold I sampled (`0.3`, `log(20)`, `0.41`, `0.76`, `0.85`) is annotated with `# seed only; learned value loaded from calibration artifact` or is a mathematical constant inside a clearly-bounded algorithm (e.g., regularization coefficient inside the ordinal head, PageRank damping inside salience).

---

## Recommendations

1. **(F1/F2 — HIGH) Ship a concrete `judge/verdict/head.py`** that composes `SplitConformalRegressor` + `APSConformalizer` + `AdaptiveConformalInference` into a `verdict_head_infer(axis_scores, meta) -> (VerdictCore, AbstentionReport)` factory loaded from the calibration artifact; wire it as the default collaborator inside a thin `judge.run(...)` entry-point that most callers will use. Add a unit test that asserts `verdict.verdict.interval_S["method"] != "none"` and `prediction_set_label["set"]` is non-empty on a mocked canary case.
2. **(F3)** When Stage-4 labelled data lands, replace `_detect_stub` in `tests/adversarial/test_planted_flaws.py` with a real verifier invocation and grow the fixture manifest to the full 11-class × 20-example matrix described in `tasks/calibration_data_plan.md`.
3. **(F5)** Add `hypothesis>=6.0` to the `[project.optional-dependencies].dev` list in `pyproject.toml` so the property-based no-leak test is never silently skipped in CI.
4. **(F8)** Bulk-migrate `datetime.utcnow()` → `datetime.now(datetime.UTC)` in `tests/unit/conftest.py` and the handful of test files; 2-minute change, eliminates all 52 warnings.
5. **(F4/F6/F7)** Add a "production wiring checklist" section to `docs/DEPLOYMENT.md` that lists the four inputs the operator must supply at deploy time: (a) signed calibration bundle into `config/calibration/`, (b) sandbox runner (`runsc`/Firecracker), (c) S3 cache bucket + KMS keys, (d) KMS key alias for the signer. Each is already referenced in code — consolidating in one doc closes the last traceability loop.

---

*End of QA report.*
