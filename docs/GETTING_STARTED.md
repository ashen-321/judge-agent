# Getting Started — Judge Agent v5

A 15-minute walkthrough. You'll install the judge, run it on a canary
artifact, read the verdict, and verify the audit trail.

This guide assumes you're on Linux or macOS with Python 3.11+ available.

---

## 0. What the judge does

The Judge Agent appraises open-ended LLM-agent outputs on four
properties — **trustworthiness, soundness, novelty, feasibility** —
across an **eight-axis rubric** (logical, math, grounding, novelty,
feasibility, fragility, reproducibility, risk). It emits a **signed,
hash-chained, conformally-calibrated verdict** that an auditor can
replay and a compliance reviewer can trace end-to-end.

It is NOT a generator; it does not write code or rewrite papers. It
produces evidence-anchored judgments with calibrated uncertainty.

Read `docs/GLOSSARY.md` if unfamiliar with "conformal prediction,"
"semantic entropy," or "N_eff."

---

## 1. Install

```bash
# 1. Clone + cd in
cd /path/to/judge-agent

# 2. Create an isolated environment (uv recommended; pip works)
uv venv --python 3.11
source .venv/bin/activate

# 3. Install the package + dev extras (tests, lint, hypothesis)
uv pip install -e .[dev]

# Or with plain pip:
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
```

Optional provider SDKs are lazy — only install what you'll actually
call:

```bash
uv pip install -e .[providers-openai]   # openai + anthropic + groq via OpenAI-compat
uv pip install -e .[providers-gemini]   # google-genai
```

AWS Bedrock providers use `boto3`, which is already a core dependency.

---

## 2. Configure

Copy the environment template and edit:

```bash
cp env.sample .env
```

Minimum viable settings for a local smoke test (no real provider calls):

```bash
# .env
JUDGE_PROFILE=standard_research
JUDGE_CALIBRATION_ID=cal-canary-seed
JUDGE_CODE_VERSION=dev
JUDGE_LOG_LEVEL=INFO

JUDGE_SIGNING_BACKEND=file
JUDGE_SIGNING_KEY_PATH=./.keys/signing_p256.pem
AUDIT_LOG_BACKEND=jsonl
AUDIT_LOG_PATH=./.state/audit.jsonl
RESPONSE_CACHE_BACKEND=jsonl
RESPONSE_CACHE_PATH=./.state/response_cache.jsonl

PROMETHEUS_PORT=9464
```

For real traffic add provider credentials:

```bash
# Bedrock (uses default AWS credential chain)
AWS_REGION=us-east-1

# Or OpenAI-compatible (works for OpenAI, Anthropic direct, Groq, Together, Fireworks, local vLLM)
OPENAI_COMPAT_OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_COMPAT_OPENAI_API_KEY=sk-...
OPENAI_COMPAT_OPENAI_MODELS=gpt-4o,gpt-4o-mini
```

Mint a local signing key (dev only):

```bash
mkdir -p .keys .state
python -c "
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    Encoding, PrivateFormat, NoEncryption,
)
k = ec.generate_private_key(ec.SECP256R1())
open('.keys/signing_p256.pem', 'wb').write(
    k.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
)
print('wrote .keys/signing_p256.pem')
"
```

For production use `JUDGE_SIGNING_BACKEND=aws_kms` and set
`AWS_KMS_KEY_ID`.

---

## 3. Verify the install

Run the unit + integration suite. Everything must pass offline:

```bash
python -m pytest -q
```

Expected: **315 passed, 2 skipped** (the two skips are `bench/live_latency`
which runs in staging only, and the `hypothesis` property test if that
dev extra is unavailable).

Smoke-check the scripts:

```bash
# alerts are in sync with profiles (CI gate)
python -m scripts.gen_alerts --check

# canary eval scaffolding collects cleanly
python -m scripts.canary_eval --help
```

---

## 4. Run your first verdict (canary fixture)

The repo ships 5 canary fixtures under `tests/canary/fixtures/`. The
simplest end-to-end exercise is to evaluate them:

```bash
python -m scripts.canary_eval --fixtures tests/canary/fixtures/ --report report.json
echo "exit: $?"    # 0 = PASS, 1 = FAIL, 2 = SETUP ERROR
```

Expect exit `0` (PASS) — the canary fixtures ship with embedded
`expected_verdict` fields so scoring works offline without a calibration
bundle. If any fixture fails, exit is `1`.

Inspect the generated report:

```bash
cat report.json | jq '.'
```

---

## 5. Produce a calibration artifact (one-time setup)

Calibration is where the judge **learns** all decision-path thresholds
(hard gates, τ_reject, τ_accept, NLI τ_ent, conformal quantiles).
Without it, the judge emits `abstention.reason = calibration_missing`.

For local dev you can bootstrap with synthetic items:

```bash
mkdir -p config/calibration/raw
# Place JSONL files, one labeled example per line. Schema lives in
# judge/calibration/trainer.py::CalibrationItem.
# Minimum: 300 items per profile for M1 (unblocks Stage 4 code).
# Production target: 2,000 per profile.
```

Kick off the pipeline:

```bash
python -m scripts.calibrate \
    --raw config/calibration/raw \
    --out config/calibration \
    --profile standard_research
```

On success you get `config/calibration/<calibration_set_id>/` holding
`ordinal_head.pt`, `thresholds.yaml`, `conformal_quantiles.npz`,
`priors.yaml`, `metadata.json`, and a KMS signature. Release-gate
invariants (§A.5 / §B.9 / §C.9) are checked; any failure refuses the
promotion.

Wire the new artifact into production via the ONLY supported swap path:

```bash
python -m scripts.rollout_calibration --new <calibration_set_id>
```

The rollout runs a 15-minute canary soak + 7-day shadow-mode coverage
check before activating. Rollback is a one-line flip:

```bash
python -m scripts.rollout_calibration --rollback
```

See `docs/DEPLOYMENT.md` for the full rollout procedure.

### 5.1 Shortcut: the shipped `default-v0` bundle

For local development or first-agent integrations you don't need to run the
full calibration pipeline. The repo ships `calibration/default-v0/artifact.json`
with hand-set thresholds + reliability priors. It's **unsigned** and **not
for production judgments** (the server logs a warning on load), but it is
enough to get non-uniform label probabilities and end-to-end abstention
diagnostics.

Pair it with the bundled `judge.wiring_anthropic` wiring:

- Bedrock Anthropic + optional Mantle providers (qwen/mistral/zhipu/…).
- **Multi-juror debate** (DDCR) across cross-family jurors — default jury
  size is 5.
- **Per-juror `LogicalVerifier` fan-out** so each claim gets independent
  evidence channels.
- **`*-latest` model-id resolver** — entries like `claude-opus-latest`
  query Bedrock for the newest Opus at startup.
- Heuristic verdict head (trained ordinal head + conformal CP are
  follow-ups).

```bash
# 1. Copy the env template (auto-loaded by wiring_anthropic at factory time).
cp env.sample .env

# 2. Edit .env and set at minimum:
#      JUDGE_MCP_PROVIDER_MODEL_ID=<Bedrock model id your account can invoke>
#      JUDGE_MCP_PROVIDER_REGION=<region with that model enabled>
#      JUDGE_CALIBRATION_ID=default-v0
#      JUDGE_JURY_SIZE=5                              # or 1 for single-juror
#      BEDROCK_MANTLE_URL + AWS_BEARER_TOKEN_BEDROCK  # to enable Mantle pool
#      JUDGE_JURY_POOL=<curated provider ids>         # optional allowlist

# 3. Point the MCP server at the production wiring and launch.
export JUDGE_MCP_WIRE_PY=judge.wiring_anthropic:make_judge_runner
judge-mcp --port 8085
```

Model ids are **not hardcoded** — Bedrock rotates them. Discover candidates
with `aws bedrock list-foundation-models --region <r> --by-provider anthropic`
or the AWS Bedrock console → *Model access*.

When `JUDGE_JURY_SIZE >= 3` but fewer than 2 providers can be instantiated
(e.g. no Mantle creds), the factory **refuses to start** — set
`JUDGE_JURY_SIZE=1` to opt into single-juror mode explicitly. This prevents
accidental silent downgrades.

Diagnostic abstention reasons you'll see in this mode:

| `abstention.reason` | Meaning |
|---|---|
| `calibration_missing` | `JUDGE_CALIBRATION_ID` unset or bundle not found. |
| `low_effective_channels` | Bundle loaded, but no verifier produced a usable axis score (e.g. provider unreachable → verifier degraded). Distinct from `calibration_missing` — the server is wired, the run failed. |
| *(none)* | Real verdict with non-uniform `label_probabilities`. |

After a run, `judge_status` reports: `jury_size`, `jury_intensity`,
`jury_model_ids`, `jury_model_family_counts`, `jury_actual_consensus`,
`debate_enabled`, and `live_provider_ids`.

The bundled wiring is v0: heuristic label head, `±0.1` placeholder
`interval_S` (no conformal CP). Ship your own factory via
`JUDGE_MCP_WIRE_PY` when ready.

---

## 6. Read a verdict

A verdict is a JSON document per `docs/DISCLOSURE.md`. Three tiers
(submitter / operator / auditor) see different slices. Here's what an
operator sees on the MoE-draft canary fixture from `§7` of the design:

```jsonc
{
  "verdict_id": "01HYB...",
  "verdict": {
    "label": "Conditionally_Trustworthy",
    "label_probabilities": {"Likely_Flawed": 0.03, "Unverified": 0.12,
                            "Conditionally_Trustworthy": 0.62, "Trustworthy": 0.23},
    "point_estimate_S": 0.63,
    "S_lambda": 0.61,
    "interval_S": {"lower": 0.49, "upper": 0.74, "method": "split_conformal_regression", "alpha": 0.1},
    "prediction_set_label": {"set": ["Conditionally_Trustworthy", "Trustworthy"], "method": "RAPS"},
    "agreement_invariant": {"abs_diff_ord_vs_Slambda": 0.03, "passed": true}
  },
  "confidence": {
    "score": 0.63, "aleatoric_approx": 0.09, "epistemic_approx": 0.10,
    "semantic_entropy_normalized": 0.42, "perturbation_stability": 0.77,
    "ood_flag": false, "dominant_component": "epistemic"
  },
  "rationale": {
    "prose": "...",                     // rendered FROM the claim tree
    "load_bearing_claims": [...],       // which claims drove the label
    "dissent_log": [...]
  },
  "remediation": [
    {"claim_id": "c1", "issue_type": "unverifiable_empirical",
     "suggested_fix": "Release checkpoints to enable independent recomputation of validation PPL.",
     "expected_impact_on_S": 0.12}
  ],
  "jury": {
    "n_jurors": 3, "intensity": "one_round_debate",
    "model_family_counts": {"anthropic": 1, "google": 1, "meta": 1},
    "construction_rationale": {"triggering_rule": "default_moderate", ...}
  },
  "abstention": {"recommended": false, "reason": null},
  "provenance": {
    "calibration_set_id": "cal-2026-q2",
    "verdict_hash": "sha256:...",
    "prev_hash": "sha256:...",
    "signature": {"key_id": "...", "alg": "ECDSA-P256", ...},
    "retrieval": {"snapshot_id": "...", "index_hash": "sha256:..."}
  },
  "disclosure_level": "operator",
  "redactions_applied": ["provenance.provider_response_cache_ref",
                        "provenance.pre_redaction_artifact_hash"]
}
```

**How to read it:**

1. `verdict.label` — the headline. Four levels: Likely_Flawed <
   Unverified < Conditionally_Trustworthy < Trustworthy.
2. `verdict.prediction_set_label` — the **calibrated uncertainty set**
   (not just the mode). A prediction set of size 1 is confident; size
   > 1 means the judge genuinely can't distinguish the labels in the
   set at the configured α.
3. `verdict.interval_S` — conformal interval on the continuous
   aggregate. Wider means lower confidence.
4. `confidence.dominant_component` — which kind of uncertainty dominates.
   Determines the escalation (see §7.1 below).
5. `rationale.load_bearing_claims` — the evidence the verdict hinges on.
   All prose is rendered FROM these; never authored over them.
6. `remediation` — what to change to raise the label.
7. `provenance.verdict_hash` — plug this into
   `scripts/replay_verdict.py` for a byte-identical regeneration.

### 6.1 v0.11 additions to the verdict payload

These fields were either missing or hardcoded in v0.1; v0.11 fills
them from real signals. Clients can rely on their presence.

**`axes[*].components` — new `__aggregator__` row.** Every axis carries
one extra component entry whose `verifier_id` is `__aggregator__` with
the ESS-aggregation diagnostic:

```jsonc
{
  "verifier_id": "__aggregator__",
  "n_eff": 1.28,           // effective sample size after correlation
  "k": 184,                // raw verifier result count
  "capped_logit": -3.29,   // after τ·tanh soft-cap
  "tau": 3.39,             // log(20) · √n_eff
  "method": "ess_tanh_v1"
}
```

If you consume `components` as a verifier-only list, filter out
entries whose `verifier_id` starts with `__`.

**`confidence.*`** — populated from ensemble-diversity + semantic-
entropy proxies. `dominant_component` picks among
`aleatoric | epistemic | semantic | perturbation` per §2.5.

**`faithfulness_audit`** — non-null when any logical verifier ran.
Surfaces the mistake-injection probe result as `faithful_rate ∈ [0,1]`.

**`uncertainty_decomposition`** — mirrors the confidence signals with
`method: "ensemble_diversity_v1"` and the §2.5 caveat inlined.

**`jury.actual_consensus`** — a real float when debate ran (was
`null` through v0.1).

**`abstention.reason = budget_exhausted`** — now fires on partial
panels instead of emitting confident wrong labels.

---

## 7. Use cases

### 7.1 Research-claim review

**You have:** a paper draft or arXiv submission whose empirical claims
need checking.

**Use:** `profile=standard_research`; enable `retrieval`, `math_cas`,
`logical`, `novelty` verifiers. The prior-art hunter is the star of
this show — it catches near-miss citations (e.g., the §7 example:
Shazeer 2017 `CV²` loss mis-attributed to Fedus 2021 Switch).

```python
from judge.orchestrator import judge

verdict = judge(
    raw_artifact=open("path/to/draft.md").read(),
    artifact_type=ArtifactType.PROSE,
    policy=load_profile("standard_research"),
    # ... see §7.4 for full call signature
)
```

**What to watch in the verdict:**
- `c_k.status = supported_with_attribution_correction` → fix the
  citation, not the math.
- `confidence.dominant_component = epistemic` → more verifiers /
  retrieval passes would tighten the interval.
- `remediation[*].expected_impact_on_S` → the highest-ROI fix.

### 7.2 Engineering deliverable review

**You have:** a design proposal with resource / throughput / deadline
constraints.

**Use:** `profile=engineering`; enable `sandbox`, `simulator`,
`math_cas`, `logical`, `retrieval`. Feasibility weight is 0.30.

```python
from judge.orchestrator import judge

verdict = judge(
    raw_artifact=open("path/to/proposal.md").read(),
    artifact_type=ArtifactType.PROSE,
    policy=load_profile("engineering"),
    # ... see §7.4 for full call signature
)
```

**What to watch:**
- `axes.feasibility.interval` wider than 0.2 → simulator can't bound
  the numbers; ask for more declared constraints.
- `abstention.reason = structural_disagreement` → the sandbox and the
  simulator disagreed on a load-bearing claim. Surface both.

### 7.3 Safety-critical / policy argument (feature-flagged in v1)

Enable `safety_critical` in `config/default.yaml::enabled_profiles` once
Stage-5 exit is met. This profile raises `n_jurors` to 11, `DDCR(3)`,
consensus 0.85, and widens α to 0.05.

### 7.4 Batch / pipeline integration

Every `judge()` call is **idempotent**: calling twice with the same
artifact + policy + calibration id returns the cached verdict byte-for-
byte. Safe to put behind any retryable queue.

```python
from judge.orchestrator import judge
from judge.memory import VerdictMemory

memory = VerdictMemory.open(".state/verdicts.jsonl")
verdict = judge(
    raw_artifact=open("artifact.md").read(),
    artifact_type=ArtifactType.PROSE,
    submission_id="sub-abc123",
    tenant_id="tnt-alpha",
    provider=router.route("strong_reasoning"),
    verifiers=[LogicalVerifier(...), MathCASVerifier(), RetrievalVerifier(...)],
    policy=load_profile("standard_research"),
    budget=Budget(tokens=250_000, wall_clock_s=180),
    memory=memory,
    build_jury=build_jury,
    aggregate=aggregate_fn,
    verdict_head_infer=head.infer,
    explain=explainer.render,
    emit=emitter.build_and_emit,
)
```

### 7.5 Serve over MCP (agent integration)

**You have:** a skill (e.g., DOVA) or another agent that produces artifacts
and needs a verdict over the wire.

**Use:** the bundled MCP server. It exposes `judge()` over streamable HTTP
so any MCP client — Claude Code, a custom agent, another MCP-aware service
— can submit an artifact and receive a signed verdict without touching the
Python API.

```bash
# Local, no auth
python -m judge.mcp_server --port 8085

# Remote-ready + bearer auth
JUDGE_MCP_BEARER_TOKEN=$(openssl rand -hex 32) \
python -m judge.mcp_server --host 0.0.0.0 --port 8085

# After `pip install -e .`:
judge-mcp --port 8085
```

Tools exposed by the server:

| Tool | Purpose |
|---|---|
| `judge_evaluate(artifact, profile, artifact_type, submission_id, tenant_id, adversarial_flag)` | Run judge() on an artifact; returns the full verdict dict. |
| `judge_replay(verdict_hash, audit_log_path)` | Thin wrapper over `scripts/replay_verdict.py`. |
| `judge_status()` | Liveness + wiring introspection (use this to detect a mis-deployed server). |

Configuration (CLI flag → env var → default):

| Flag | Env var | Default |
|---|---|---|
| `--host` | `JUDGE_MCP_HOST` | `0.0.0.0` |
| `--port` | `JUDGE_MCP_PORT` | `8085` |
| `--path` | `JUDGE_MCP_PATH` | `/mcp` |
| `--bearer-token` | `JUDGE_MCP_BEARER_TOKEN` | unset (auth off) |
| `--wire` | `JUDGE_MCP_WIRE_PY` | `judge.wiring:make_judge_runner` |
| `--require-production-wiring` | `JUDGE_MCP_REQUIRE_PRODUCTION_WIRING` | off |
| `--allowed-hosts` | `JUDGE_MCP_ALLOWED_HOSTS` | unset (localhost-only) |
| `--allowed-origins` | `JUDGE_MCP_ALLOWED_ORIGINS` | unset (localhost-only) |
| `--disable-dns-rebinding-protection` | `JUDGE_MCP_DISABLE_DNS_REBINDING` | off |

`wiring_anthropic` also honors:

| Env var | Default | Purpose |
|---|---|---|
| `JUDGE_CALIBRATION_ID` | unset | Bundle id to load (e.g. `default-v0`). |
| `JUDGE_CALIBRATION_ROOT` | `./calibration` | Directory holding `<bundle_id>/artifact.json`. |
| `JUDGE_MCP_PROVIDER_MODEL_ID` | unset (offline-stub fallback) | Bedrock model id. Not hardcoded — set in `.env`. |
| `JUDGE_MCP_PROVIDER_REGION` | `$AWS_REGION` (else offline-stub fallback) | Bedrock region. |
| `JUDGE_MCP_SKIP_PROVIDER_PROBE` | off | Bypass the startup Converse probe. |
| `JUDGE_ENV_FILE` | `.env` | Path to the .env file `wiring_anthropic` loads. |
| `JUDGE_JURY_SIZE` | `5` | Desired jurors (1..11). `>=3` with `<2` live providers → factory refuses to start. |
| `JUDGE_JURY_SEED` | `0` | Deterministic temperature schedule + tie-breaks. |
| `JUDGE_JURY_INTENSITY_FLOOR` | `auto` | `auto` respects profile ceiling; `single_pass` disables debate. |
| `JUDGE_JURY_POOL` | unset (all live providers) | Comma-separated provider ids the jury may draw from. Must match `id:` values in `config/providers.yaml`. Duplicate `model_id`s are auto-deduplicated. |
| `JUDGE_DISABLE_MATH_CAS` (v0.11) | unset (CAS on) | Set to `1` / `true` / `yes` to skip appending `MathCASVerifier` to the fan-out list. Normally leave this off — CAS is in-process SymPy, costs nothing on non-math claims, and unlocks §2.4 structural-disagreement abstention. |
| `BEDROCK_MANTLE_URL` + `AWS_BEARER_TOKEN_BEDROCK` | unset | Required to instantiate Mantle providers (qwen/mistral/zhipu/deepseek/moonshot/nvidia). |

**Exposing under a non-localhost hostname.** The MCP SDK ships with DNS-rebinding
protection that rejects Host/Origin headers outside a built-in localhost set with
HTTP `421 Misdirected Request`. When putting the server behind a public hostname,
add it to the allowlist:

```bash
python -m judge.mcp_server --port 8085 \
    --allowed-hosts "mcp1.example.com:8085,localhost:8085" \
    --allowed-origins "https://mcp1.example.com"
```

Or disable the check entirely when behind a trusted reverse proxy:
`--disable-dns-rebinding-protection`.

**Wiring override.** The server invokes a factory returned from the
`module:factory` path in `--wire` / `JUDGE_MCP_WIRE_PY` (same convention as
`JUDGE_CANARY_WIRE_PY` used by `scripts/canary_eval.py`). The default
(`judge.wiring:make_judge_runner`) is a **thin reference wiring**: no real
verifiers, no network, and — until a calibration bundle is registered (§5) —
every verdict returns `abstention.reason = calibration_missing` with a real
signed `verdict_hash`.

Two ways out of the stub:
1. **Bundled `judge.wiring_anthropic`** — Bedrock Anthropic provider (offline
   fallback if boto3 / creds are missing) + `LogicalVerifier` + heuristic
   bundle-driven verdict head. See §5.1 for activation. Good enough to
   unblock agent integrations; not a substitute for real calibration.
2. **Your own factory** — any `callable(request_dict) -> verdict_dict`.
   Expose a `describe_wiring()` in the same module and the server's
   `judge_status` tool and startup log will pick it up automatically.

The `--require-production-wiring` flag (`JUDGE_MCP_REQUIRE_PRODUCTION_WIRING=1`)
makes the server refuse to start when the resolved wire module reports
`wiring=thin_reference`, preventing an accidental stub deploy.

**Security.** Bearer auth is off by default; when a token is configured the
server compares with `hmac.compare_digest` and rejects non-matches with
`401`. Pair `--host 0.0.0.0` with a bearer token or a reverse proxy before
exposing remotely. The middleware is a forward-compatible stub — swap it
for JWT / OAuth2 later without touching the tool handlers.

**Quick client probe** (Python MCP client):

```python
import asyncio
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamablehttp_client

async def probe():
    async with streamablehttp_client("http://127.0.0.1:8085/mcp") as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            print((await s.call_tool("judge_status", {})).content[0].text)

asyncio.run(probe())
```

### 7.6 Auditor replay

Given a verdict hash, regenerate it byte-identically on deterministic
fields:

```bash
python -m scripts.replay_verdict 8a3f...cb21 --report replay.json
```

Byte-diff output:
- Deterministic fields (scores, CP intervals, claim-graph hash) MUST
  match bitwise.
- Stochastic fields (sample texts, debate transcripts) are checked for
  same-semantic-cluster equivalence instead.

Replay is **hermetic**: no external network, no KMS calls outside the
original tenant scope. Set `JUDGE_REPLAY_TENANT_SCOPE` to the original
tenant.

---

## 8. Verify an emitted verdict

Three checks an auditor runs:

### 8.1 Signature

```python
from judge.security.signing import VerdictSigner
from judge.emitter import canonical_bytes_for

signer = VerdictSigner.from_env()
ok = signer.verify(canonical_bytes_for(verdict), verdict.provenance.signature)
assert ok, "signature does not verify"
```

### 8.2 Hash chain

```python
from judge.observability.audit_log import JSONLAuditLog
log = JSONLAuditLog(".state/audit.jsonl")
assert log.verify_chain(), "audit log chain is broken"
```

### 8.3 Replay

```bash
python -m scripts.replay_verdict <verdict_hash> --report replay.json
echo $?   # 0 on byte-identical deterministic regeneration
```

---

## 9. Observability

Prometheus text exposition is on `:${PROMETHEUS_PORT}`:

```bash
curl -s localhost:9464/metrics | grep judge_
```

Key signals (full list in `docs/runbooks/`):

| Metric | Meaning |
|---|---|
| `judge_verdict_wall_clock_seconds{profile}` | p50/p95 per profile — drives latency SLO alerts |
| `judge_verdict_cost_usd{profile}` | per-verdict $ — drives cost-cap alerts |
| `judge_canary_ece_debiased` | release-gate ECE |
| `judge_shadow_aci_coverage` | 7-day drift trigger |
| `judge_abstention_reason_count{reason}` | where the judge gives up |
| `judge_provider_drift_distance{model_id}` | canonical-prompt drift |
| `judge_verifier_circuit_breaker_open{verifier}` | when a verifier is degraded |
| `judge_jury_model_family_counts{family}` | family diversity audit |

Traces: OTLP endpoint from `OTEL_EXPORTER_OTLP_ENDPOINT`.
Logs: structured JSON on stdout.

---

## 9.5 Doctor (comprehensive health check)

Before rolling into production — or when debugging a mis-deployed server —
run the doctor. It reports configuration, operational health, and downstream
dependency status in a single pass:

```bash
python -m scripts.doctor                    # text, all categories
python -m scripts.doctor --category config  # config only (config|ops|deps)
python -m scripts.doctor --probe-network    # live TCP / AWS probes
python -m scripts.doctor --json             # machine-readable
```

Exit codes match `scripts/canary_eval.py`: **0** all-pass, **1** any FAIL,
**2** warnings-only. Example (fresh clone, no calibration):

```
[Configuration]
  PASS  python.version          Python 3.11.x
  WARN  calibration.bundle      no JUDGE_CALIBRATION_ID set; …
        → python -m scripts.calibrate --raw … --out …
  PASS  signing.config          backend=file; key=./.keys/signing_p256.pem
[Operational]
  PASS  signing.roundtrip       ECDSA-P256 sign+verify ok
  PASS  mcp.wiring_dryrun       wire=judge.wiring:make_judge_runner dt=3ms …
[Downstream]
  SKIP  downstream.gemini       GOOGLE_API_KEY unset (gemini not configured)
Summary: 12 pass, 5 warn, 0 fail, 8 skip
```

Probes that exercise live paths (signer sign+verify, audit-log chain
verification, MCP wiring dry-run) run offline by default. `--probe-network`
adds: Bedrock Mantle TCP probe, `sts.get_caller_identity`, `kms.describe_key`,
`s3.list_buckets`, and OTLP endpoint TCP probe.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| All verdicts are `Unverified` with `abstention.reason = calibration_missing` | No signed calibration artifact loaded. | Run `scripts/calibrate.py` then `scripts/rollout_calibration.py`. For a dev shortcut: `JUDGE_CALIBRATION_ID=default-v0` + `JUDGE_MCP_WIRE_PY=judge.wiring_anthropic:make_judge_runner` (§5.1). |
| All verdicts are `Unverified` with `abstention.reason = low_effective_channels` | Calibration bundle loaded, but no verifier produced a usable axis score (usually provider unreachable → verifier degraded). | Check the server log for a provider error. With `wiring_anthropic`, confirm `JUDGE_MCP_PROVIDER_MODEL_ID` is valid for your region and AWS creds resolve. |
| `judge-mcp` exits at startup with `wiring_anthropic.insufficient_providers` | `JUDGE_JURY_SIZE >= 3` but fewer than 2 providers could be instantiated. | Either add creds (`BEDROCK_MANTLE_URL` + `AWS_BEARER_TOKEN_BEDROCK` for Mantle families) so more providers come up, or set `JUDGE_JURY_SIZE=1` to opt into single-juror mode explicitly. |
| Bedrock error "`temperature` is deprecated for this model" | Some newer Anthropic models (e.g. `claude-opus-4-7`) reject the `temperature`/`topP` inference params. | Auto-handled: the provider retries once without them and remembers the decision. If you still see the error as a hard failure, restart the server to pick up the auto-retry fix. |
| `model_id_resolver.claude.no_region` in startup log | `*-latest` entries need an AWS region to call `list_foundation_models`. | Set `JUDGE_MCP_PROVIDER_REGION` or `AWS_REGION`. Failing that, the resolver falls back to the pinned `model_id` in `providers.yaml`. |
| `abstention.reason = budget_exhausted` with `verdict=null` (v0.11) | Panel hit `JUDGE_WALL_CLOCK_SECONDS` before reaching consensus. v0.11 now abstains instead of emitting a confident label on partial evidence. | Raise `JUDGE_WALL_CLOCK_SECONDS`, lower `JUDGE_JURY_SIZE`, or set `JUDGE_JURY_INTENSITY_FLOOR=single_pass` to disable debate. |
| `label_probabilities` now spread only ~2 orders of magnitude (v0.11) | Intended. The v0.1 naive aggregator saturated to ~11 orders (`P(Trustworthy)=1e-11`); v0.11 ESS + `τ·tanh` soft-cap bounds the logit at `τ=log(20)·√N_eff`. | Nothing to fix. This is the §2.4-compliant behavior. |
| New `__aggregator__` row in `axes[*].components` (v0.11) | Per-axis ESS aggregation diagnostic. | Filter out entries whose `verifier_id` starts with `__` if your downstream code counts "real" verifiers. |
| `verifier_id: "math_cas"` rows appearing on math claims (v0.11) | Second channel class (SymPy, in-process) now runs by default. | Intended. Set `JUDGE_DISABLE_MATH_CAS=1` to opt out if a downstream consumer hard-expected only LLM verifiers. |
| `UnattributedClaimError` at verifier time | A Claim reached the orchestrator without `SubmissionProvenance`. | Check the decomposer isn't bypassing `ingestor.py`. Every claim MUST carry provenance. |
| `NetworkAtVerifyTimeError` | A verifier declared `requires_network=True`. | That's intentional — retrieval uses a snapshot, not live web. Build the snapshot offline; point `retrieval.snapshot_id` at it. |
| `HomogeneousJuryError` | Any model family > 50% of jurors. | Add diverse families to `config/providers.yaml::routing.debate_adversary_*` chains. |
| `SignatureMismatchError` on calibration load | Signing key rotated past the 2-window retention. | Re-run `scripts/calibrate.py` to produce a new signed artifact, then `scripts/rollout_calibration.py --new <id>`. |
| p95 latency regressing | See `docs/runbooks/latency_slo_breach.md`. | Rotate out the slow provider via `config/providers.yaml::routing`. |
| Runaway cost on a single verdict | Per-verdict token cap = 2× profile SLO. | Already hard-stopped with `abstention.reason = budget_exhausted`; check the runbook. |

---

## 11. Where to go next

- `docs/release-notes-v0.11.md` — latest release (§2.4 aggregator fix,
  CAS channel, confidence + faithfulness audit)
- `docs/release-notes-v0.1.md` — initial multi-juror release
- `docs/DEPLOYMENT.md` — production topology, rollout, scaling
- `docs/THREATS.md` — threat model + red-team cadence
- `docs/DISCLOSURE.md` — field-level tier policy
- `docs/ACCEPTANCE.md` — PERFORMANCE TARGETS proof surface
- `docs/GLOSSARY.md` — uncertainty terms
- `docs/runbooks/` — one per alert; symptom → diagnose → mitigate
- `tasks/calibration_data_plan.md` — blocking deliverable before Stage 4

For deeper reference: `judge_agent_design_4.md` (v0.4 design doc) and
`judge_agent_deplyoy_4.md` (v5 deploy spec) are the source of truth.

---

*Stuck? File an issue and include the verdict's `verdict_hash` and the
`calibration_set_id` so the replay harness can reproduce the state.*
