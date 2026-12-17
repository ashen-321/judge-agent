# Judge Agent

Production-grade judge that appraises open-ended LLM-agent outputs. Each
verdict scores eight axes (`logical`, `math`, `grounding`, `novelty`,
`feasibility`, `fragility`, `reproducibility`, `risk`) and assigns one of
four labels (`Likely_Flawed`, `Unverified`, `Conditionally_Trustworthy`,
`Trustworthy`), or abstains with a reason from a closed set. Schemas live
in `schemas/`.

**Deployable** here means: an on-call engineer can run it, an auditor can
replay a verdict, a compliance reviewer can trace a decision end-to-end,
and a cost owner can cap runaway spend.

## Layout

- `judge/` — pipeline (orchestrator, decomposer, jury, debate, emitter),
  plus `aggregator/`, `calibration/`, `providers/`, `verifiers/`,
  `verdict/`, `uncertainty/`, `security/`, `observability/`.
- `schemas/` — Pydantic models for claims, evidence, jury, provenance,
  solutions, and verdicts.
- `config/` — `default.yaml`, `providers.yaml`, `disclosure.yaml`,
  `profiles/`, `alerts/`, `abstention_templates/`.
- `calibration/` — calibration bundles (`default-v0` ships with the repo).
- `scripts/` — operational CLIs (calibrate, rollout, replay, canary, doctor, …).
- `tests/` — unit, integration, canary, adversarial, replay, bench.
- `docs/` — guides, runbooks, release notes.

## Install

```bash
uv pip install -e .[dev]
# or: pip install -e .[dev]

# verify the install (offline)
python -m pytest -q
```

## Run the canary fixtures (dev)

```bash
cp env.sample .env
python -m scripts.canary_eval --fixtures tests/canary/fixtures/ --report canary_report.json
```

## Calibrate

```bash
python -m scripts.calibrate --raw <dir-of-labeled-jsonl>/ --out calibration/ \
    --nli-revision <pinned-nli-revision>
# writes calibration/<calibration_set_id>/artifact.json (the loader's layout)
```

## Roll out a new calibration artifact (blue/green, no pod restart)

```bash
python -m scripts.rollout_calibration --new <calibration_set_id> --canary-window 15m
# revert: python -m scripts.rollout_calibration --rollback
# then set JUDGE_CALIBRATION_ID to the reported active_id and reload
```

## Replay a verdict

```bash
python -m scripts.replay_verdict <verdict_hash>
```

## Profiles

Profiles live in `config/profiles/`. `quick_screen`, `standard_research`,
and `engineering` are enabled; `math_proof` and `safety_critical` are
feature-flagged off (`enabled: false`).

## Invariants (non-negotiable)

1. Evidence ledger is the source of truth. Prose is rendered from the
   claim graph, never authored over it.
2. Every numeric threshold in the decision path is learned.
3. Dual conformal layers always emitted (regression + APS/RAPS).
4. Shadow ACI always runs in parallel with split-CP.
5. Circuit breakers degrade, never fail.
6. No network at verify time.
7. Hash-chained signed verdicts (KMS-backed ECDSA-P256).

## MCP server

Expose the judge over streamable HTTP so external clients (Claude Code skills,
other MCP servers, other agents) can submit artifacts and receive signed
verdicts:

```bash
python -m judge.mcp_server --port 8085
# or: python -m judge --port 8085
# or, after `pip install -e .`:
judge-mcp --port 8085
```

Tools: `judge_evaluate`, `judge_replay`, `judge_status`.

| Flag | Env var | Default | Purpose |
|---|---|---|---|
| `--host` | `JUDGE_MCP_HOST` | `0.0.0.0` | Bind address |
| `--port` | `JUDGE_MCP_PORT` | `8085` | Bind port |
| `--path` | `JUDGE_MCP_PATH` | `/mcp` | MCP endpoint path |
| `--bearer-token` | `JUDGE_MCP_BEARER_TOKEN` | unset | Require `Authorization: Bearer <token>` when set |
| `--wire` | `JUDGE_MCP_WIRE_PY` | `judge.wiring:make_judge_runner` | Swap the judge pipeline factory without touching server code. `judge.wiring_anthropic:make_judge_runner` is the bundled production-ish wiring (Bedrock Anthropic + `LogicalVerifier`). |
| `--require-production-wiring` | `JUDGE_MCP_REQUIRE_PRODUCTION_WIRING` | off | Refuse to start if the wire module reports `wiring=thin_reference`. |
| `--allowed-hosts` | `JUDGE_MCP_ALLOWED_HOSTS` | unset (localhost only) | Comma-separated Host header allowlist. Required when exposing under a non-localhost hostname (e.g. `mcp1.example.com:8085,localhost:8085`) — the MCP SDK's DNS-rebinding protection rejects unknown hosts with 421 otherwise. |
| `--allowed-origins` | `JUDGE_MCP_ALLOWED_ORIGINS` | unset (localhost only) | Comma-separated Origin header allowlist. |
| `--log-level` | `JUDGE_MCP_LOG_LEVEL` | `info` | uvicorn log level (`debug`/`info`/`warning`/`error`). |
| `--disable-dns-rebinding-protection` | `JUDGE_MCP_DISABLE_DNS_REBINDING` | off | Turn Host/Origin validation off entirely. Only safe behind a trusted reverse proxy. |

The default wiring (`judge.wiring`) is a thin reference stub: it runs no
verifiers and emits verdicts with `abstention.reason = calibration_missing`.
Install production wiring by setting `JUDGE_MCP_WIRE_PY` to your own factory (same convention as
`JUDGE_CANARY_WIRE_PY`). Pair `--host 0.0.0.0` with a bearer token or a
reverse proxy before exposing remotely.

**Bundled production wiring** (`judge.wiring_anthropic`). One-command upgrade
from the stub. Ships with:

- **Multi-family provider pool.** Bedrock Anthropic + Bedrock Mantle
  (qwen / mistral / zhipu / deepseek / moonshot / nvidia) instantiated from
  `config/providers.yaml` at startup.
- **Multi-juror debate.** N independent jurors (default 5) drawn cross-family
  from `JUDGE_JURY_POOL`; `judge.debate.run_debate` (DDCR) runs on disputed
  claims and writes `jury.actual_consensus` back into the verdict.
- **Per-juror `LogicalVerifier` fan-out.** Up to `k_verifier_fanout` (=3)
  independent evidence channels per claim.
- **Symbolic math channel (v0.11).** In-process `MathCASVerifier` (SymPy)
  appended automatically. Second channel class → enables the
  `structural_disagreement` abstention. Disable via `JUDGE_DISABLE_MATH_CAS=1`.
- **ESS-scaled aggregator (v0.11).** ESS-scaled, channel-count-aware,
  `τ·tanh` soft-capped Bayesian aggregation. Replaces the naive
  `sigmoid(Σ log LR)` that saturated label probabilities. Each axis now
  carries an `__aggregator__` diagnostic row with `n_eff`, `k`,
  `capped_logit`, `tau`.
- **Real confidence + faithfulness (v0.11).** `confidence.*` populated
  from ensemble-diversity signals, semantic-entropy proxy, dominant-
  component rule. `faithfulness_audit` carries the mistake-injection
  faithful-rate.
- **Graceful abstention (v0.11).** `budget_exhausted` and `N_eff<2` now
  drive `abstention.reason` instead of producing confident labels on
  partial panels.
- **`*-latest` model-id resolver.** Entries like `claude-opus-latest` query
  `bedrock.list_foundation_models` at startup and pick the newest Opus the
  account can invoke. `mantle-*-latest` queries the Mantle `/models`
  endpoint the same way. Falls back to the pinned `model_id` in `providers.yaml`
  on any error.
- **Temperature/topP auto-retry.** On Bedrock's "`temperature` is deprecated
  for this model" error (seen on `claude-opus-4-7`), the provider transparently
  retries without sampling params and remembers that decision for the rest of
  the process.
- **Heuristic verdict head** (still v0). Trained ordinal head + conformal CP
  are explicit follow-ups.

Activate:

```bash
cp env.sample .env
# edit .env to set at minimum:
#   JUDGE_MCP_PROVIDER_MODEL_ID=<a Bedrock model id your account can invoke>
#   JUDGE_MCP_PROVIDER_REGION=<region with model access>
#   JUDGE_CALIBRATION_ID=default-v0
#   JUDGE_JURY_SIZE=5                               # 1 for single-juror mode
#   BEDROCK_MANTLE_URL + AWS_BEARER_TOKEN_BEDROCK   # to enable Mantle providers
#   JUDGE_JURY_POOL=claude-opus-latest,mantle-qwen3-coder,mantle-mistral-large-3,mantle-glm-5,mantle-deepseek-v3,mantle-kimi-k2,mantle-nemotron-super

export JUDGE_MCP_WIRE_PY=judge.wiring_anthropic:make_judge_runner
judge-mcp --port 8085
```

When `JUDGE_JURY_SIZE >= 3` but fewer than 2 providers successfully instantiate,
the factory refuses to start — set `JUDGE_JURY_SIZE=1` to opt into single-juror
mode explicitly.

Every verdict then carries a top-level `wiring_status=anthropic_v0` so clients
can distinguish a real abstention from a stub-server abstention. `judge_status`
reports `jury_size`, `jury_intensity`, `jury_model_family_counts`,
`jury_actual_consensus`, and `debate_enabled`.

See [docs/release-notes-v0.11.md](docs/release-notes-v0.11.md) for the
latest release (ESS-scaled aggregator + CAS channel + real
confidence) and [docs/release-notes-v0.1.md](docs/release-notes-v0.1.md)
for the initial multi-juror release.

The trained ordinal head, conformal CP intervals, and additional verifiers remain
follow-ups — see `judge/wiring_anthropic.py` for in-module notes.

## Doctor (health check)

Comprehensive pre-flight diagnostic. Reports configuration, operational
health, and downstream-dependency status in one pass:

```bash
# Human-readable report (text, colored when TTY)
python -m scripts.doctor

# Machine-readable for CI / agents
python -m scripts.doctor --json

# Focus one category
python -m scripts.doctor --category config   # or ops | deps

# Escalate presence checks to live TCP / AWS probes
python -m scripts.doctor --probe-network
```

Exit codes: `0` all-pass, `1` any FAIL, `2` warnings-only. Checks cover
profile/providers/disclosure YAMLs, calibration bundle, signing key
round-trip, audit-log hash-chain, MCP wiring dry-run, Prometheus port,
Bedrock Mantle/Runtime, Gemini, OpenAI-compat families, KMS, OTLP, and S3.
See `scripts/doctor.py` for the full check list.

## Docs

- `docs/release-notes-v0.11.md` — **latest release notes** (aggregator
  fix, CAS channel, confidence + faithfulness audit).
- `docs/release-notes-v0.1.md` — initial multi-juror release (multi-juror
  debate, provider pool, `*-latest` resolver, calibration loader).
- `docs/GETTING_STARTED.md` — walk-through from install to first verdict.
- `docs/ACCEPTANCE.md` — performance-target proofs on canary.
- `docs/DEPLOYMENT.md` — topology, scaling, rollout.
- `docs/THREATS.md` — threat model.
- `docs/DISCLOSURE.md` — per-tier field visibility.
- `docs/GLOSSARY.md` — uncertainty terms.
- `docs/runbooks/` — one per release-gate / SLO breach.
