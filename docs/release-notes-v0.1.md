# Judge Agent v0.1 — Release Notes

**Released:** 2026-05-11
**Branch:** `main`
**Previous tag:** `v0.11`

This release turns the judge-agent MCP server from a single-juror,
single-provider, graceful-abstention stub into a production-capable,
multi-juror debate system that produces real, non-uniform verdicts on
artifacts your clients care about.

---

## TL;DR

One-line upgrade from the `main` branch:

```bash
cp env.sample .env
# edit .env — set JUDGE_MCP_PROVIDER_MODEL_ID, AWS creds, JUDGE_JURY_SIZE
export JUDGE_MCP_WIRE_PY=judge.wiring_anthropic:make_judge_runner
judge-mcp --port 8085
```

Every verdict now carries `wiring_status=anthropic_v0` at the top level,
so clients can distinguish a real abstention from a stub-server
abstention.

---

## Headline features

### 1. Production wiring: `judge.wiring_anthropic`

New module (`judge/wiring_anthropic.py`) that replaces the
`judge.wiring` thin-reference stub with a real pipeline:

- **Multi-family provider pool** built from `config/providers.yaml` at
  startup. Supports Bedrock Runtime (Anthropic) + Bedrock Mantle
  (qwen / mistral / zhipu / deepseek / moonshot / nvidia). Unsupported
  families (gemini, openai-compat) skip with a warning — follow-up work.
- **Multi-juror debate** (DDCR) across cross-family jurors; default
  jury size is `5`. Wires `judge.debate.run_debate` into the
  orchestrator's `run_ddcr` callback (previously unused).
- **Per-juror `LogicalVerifier` fan-out** — one verifier instance per
  juror, capped at `policy.k_verifier_fanout` (default 3). Each uses a
  distinct `verifier_id` so the aggregator treats them as independent
  evidence channels; log-LRs combine → non-uniform label probabilities.
- **Consensus tracking.** After debate completes, `jury.actual_consensus`
  is populated in place from the mean support probability across
  debated claims. Previously always `null`.
- **Offline fallback.** If `boto3` is missing or AWS creds fail, falls
  back to the offline stub with a clear log line — same graceful
  degradation path as before.

### 2. `*-latest` model-id resolver

New module (`judge/model_id_resolver.py`). Registry entries whose `id`
ends in `-latest` (e.g. `claude-opus-latest`, `claude-sonnet-latest`,
`claude-haiku-latest`) are resolved dynamically at startup:

| Entry kind | Source | Behavior |
|---|---|---|
| `claude-*-latest` | `bedrock.list_foundation_models(byProvider="anthropic")` | Filter by family token (`opus`/`sonnet`/`haiku`), drop throughput suffixes, pick max by version-aware sort (semver tuple + datestamp, large ints treated as dates). Re-applies region prefix (`us.`, `eu.`, `apac.`) if the YAML pin used one. |
| `mantle-*-latest` | `GET {BEDROCK_MANTLE_URL}/v1/models` | Filter by family token, pick max `created` timestamp. |
| Anything else | N/A | Passes through the pinned `model_id` unchanged. |

Errors (API failure, no creds, no match) fall back silently to the
pinned `model_id` in `providers.yaml`, with a warning log.

### 3. Multi-juror env configuration

New environment variables (all read from `.env` via `python-dotenv`
loaded at factory time, `override=False`):

| Var | Default | Purpose |
|---|---|---|
| `JUDGE_JURY_SIZE` | `5` | Desired jurors (1..11). Final count = `min(this, profile.n_jurors_cap, live_providers_built)` with odd-parity. When `>=3` but `<2` live providers can be built, the factory **raises** at startup — set `=1` to opt into single-juror mode explicitly. |
| `JUDGE_JURY_SEED` | `0` | Deterministic temperature schedule + tie-breaks. |
| `JUDGE_JURY_INTENSITY_FLOOR` | `auto` | `auto` respects profile ceiling; `single_pass` disables debate regardless of size. |
| `JUDGE_JURY_POOL` | unset (all live) | Comma-separated provider ids the jury may draw from. Must match `id:` in `config/providers.yaml`. Duplicate `model_id`s are auto-deduplicated. |

Recommended curated pool (one provider per family):

```
JUDGE_JURY_POOL=claude-opus-latest,mantle-qwen3-coder,mantle-mistral-large-3,mantle-glm-5,mantle-deepseek-v3,mantle-kimi-k2,mantle-nemotron-super
```

### 4. Calibration bundle loader

New module (`judge/calibration/loader.py`) reads signed / unsigned
calibration bundles from `calibration/<bundle_id>/artifact.json`. The
repo ships `calibration/default-v0/artifact.json` with hand-set
thresholds — **unsigned, do not use for production judgments** (server
logs a warning on load).

Set `JUDGE_CALIBRATION_ID=default-v0` to activate. Signed KMS bundle
verification is a follow-up.

### 5. Bedrock `temperature`/`topP` auto-retry

`BedrockRuntimeProvider` now catches the `ValidationException` "X is
deprecated for this model" (seen on `claude-opus-4-7`) and retries once
without sampling params. Sticky on the provider instance — the decision
is remembered for the rest of the process, so subsequent calls skip the
kwargs automatically.

No configuration needed; purely a bug-fix.

### 6. Transparency in `judge_status`

`describe_wiring()` now returns:

```json
{
  "wiring": "anthropic_v0",
  "provider": "bedrock-anthropic",
  "calibration_id": "default-v0",
  "verifiers": ["logical"],
  "live_provider_ids": ["claude-opus-latest", "mantle-deepseek-v3", ...],
  "desired_jury_size": 5,
  "debate_enabled": true,
  "jury_size": 5,
  "jury_intensity": "N_round_DDCR(2)",
  "jury_model_ids": [...],
  "jury_model_family_counts": {"anthropic": 1, "qwen": 1, ...},
  "jury_actual_consensus": 0.72,
  "note": "..."
}
```

Every `judge_evaluate` response also now carries `wiring_status` at the
top level so clients can distinguish real abstentions from stub-server
abstentions without parsing `abstention.context`.

### 7. Server-side safety flags

- **`--require-production-wiring` / `JUDGE_MCP_REQUIRE_PRODUCTION_WIRING`** —
  refuse to start if the resolved wire module reports
  `wiring=thin_reference`. Prevents accidental stub deploys.
- **`describe_wiring` resolution from the configured wire module** — the
  previous code hardcoded `from judge.wiring import describe_wiring`,
  so swapping `JUDGE_MCP_WIRE_PY` left the `judge_status` tool lying
  about which wiring was active. Fixed.
- **Bedrock startup probe.** `wiring_anthropic` sends a 1-token
  Converse call at factory time. On failure, falls back to the offline
  stub with an actionable error log listing the exact Bedrock error
  (`ValidationException`, `AccessDeniedException`, etc.). Bypass with
  `JUDGE_MCP_SKIP_PROVIDER_PROBE=1`.

---

## Provider changes

`Policy` (judge/orchestrator.py) gains two fields:

| Field | Default | Use |
|---|---|---|
| `max_jurors` | 11 | Ceiling for `build_jury`. Sourced from profile `jury.n_jurors_cap`. |
| `k_verifier_fanout` | 3 | Cap on per-juror verifier fan-out. |

`BedrockRuntimeProvider.complete` now accepts `temperature: float | None`
and `top_p: float | None`; `None` omits the kwarg from
`inferenceConfig`. Existing callers unaffected (default remains `0.0`).

Bedrock Mantle provider unchanged externally; factory builder added.

---

## New files

- `judge/wiring_anthropic.py` — production wiring.
- `judge/model_id_resolver.py` — `*-latest` resolver.
- `judge/provider_factory.py` — YAML entry → live `LLMProvider`.
- `judge/calibration/loader.py` — JSON bundle loader.
- `calibration/default-v0/artifact.json` — dev bundle (unsigned).
- `docs/release-notes-v0.1.md` — this file.
- Test modules:
  - `tests/unit/test_wiring_anthropic.py`
  - `tests/unit/test_wiring_anthropic_jury.py`
  - `tests/unit/test_provider_factory.py`
  - `tests/unit/test_model_id_resolver.py`
  - `tests/unit/test_calibration_loader.py`
  - `tests/unit/test_doctor.py`
  - `tests/unit/test_mcp_auth.py`

## Modified files

- `judge/mcp_server.py` — `_resolve_describe_wiring`, `wiring_status`
  echo, `--require-production-wiring`, startup stub warning.
- `judge/orchestrator.py` — `Policy.max_jurors`, `Policy.k_verifier_fanout`.
- `judge/providers/bedrock_runtime.py` — `temperature`/`topP` auto-retry,
  `None`-friendly kwargs.
- `config/providers.yaml` — stray trailing quote on
  `claude-haiku-latest.model_id` removed.
- `pyproject.toml` — added `python-dotenv>=1.0`.
- `env.sample` — new sections for MCP, multi-juror, memory, observability;
  `JUDGE_JURY_*` variables documented inline.
- `README.md` — production-wiring section rewritten.
- `docs/GETTING_STARTED.md` — §5.1 multi-juror shortcut; §7.5 env table
  extended; §10 troubleshooting rows added.

## Deleted files

None.

---

## Configuration migration

If you were running the previous stub wiring:

```bash
# before — stub, every verdict abstains
judge-mcp --port 8085
```

now:

```bash
cp env.sample .env
# edit .env — see the Multi-juror debate section
export JUDGE_MCP_WIRE_PY=judge.wiring_anthropic:make_judge_runner
judge-mcp --port 8085
```

Minimum `.env` entries for real verdicts:

```bash
JUDGE_MCP_PROVIDER_MODEL_ID=us.anthropic.claude-opus-4-7
JUDGE_MCP_PROVIDER_REGION=us-west-2
JUDGE_CALIBRATION_ID=default-v0
JUDGE_JURY_SIZE=5                       # or 1 for single-juror
BEDROCK_MANTLE_URL=https://bedrock-mantle.us-west-2.api.aws/v1/chat/completions
AWS_BEARER_TOKEN_BEDROCK=<your-token>
JUDGE_JURY_POOL=claude-opus-latest,mantle-qwen3-coder,mantle-mistral-large-3,mantle-glm-5,mantle-deepseek-v3,mantle-kimi-k2,mantle-nemotron-super
```

---

## Known limitations (v0.1)

Still explicitly out of scope; tracked for follow-up:

- **Trained ordinal head.** Verdict head is a heuristic inverse-distance
  weighting around label anchors. Real trained `OrdinalHead` + conformal
  CP intervals (`interval_S` is a ±0.1 placeholder) are next milestones.
- **Gemini / OpenAI-compat providers.** Registered in `providers.yaml`
  but skipped by `provider_factory` with a warning. Native adapters are
  follow-up.
- **Additional verifiers.** Only `LogicalVerifier` is wired into
  `wiring_anthropic`. `retrieval`, `novelty`, `math_cas`, `formal_smt`,
  `sandbox`, and `simulator` exist in the codebase but aren't
  instantiated by this wiring — they need per-verifier config
  (retrieval snapshot id, CAS backend, sandbox runtime) that's
  deployment-specific.
- **KMS bundle signing verification.** Loader reads `signature_bytes`
  but does not verify. Production deploys should gate unsigned
  bundles via operator policy.
- **Jury construction from routing table.** `config/providers.yaml` has
  `debate_adversary_a` / `debate_adversary_b` capability classes that
  the real `Router` supports. `wiring_anthropic` picks adversary/judge
  roles positionally from `jury.model_ids` instead. Router integration
  is follow-up.

---

## Verification

Full unit suite: **336 tests pass** (was 311 pre-release).

Smoke test (live):

```bash
python -c "
from judge.wiring_anthropic import make_judge_runner, describe_wiring
make_judge_runner()
print(describe_wiring())
"
```

Expected on a correctly-configured `.env`:

```
wiring_anthropic.dotenv_loaded path=.env
wiring_anthropic.provider bedrock model=us.anthropic.claude-opus-4-7 region=us-west-2 probe=ok
wiring_anthropic.bundle_loaded id=default-v0
{'wiring': 'anthropic_v0', 'provider': 'bedrock-anthropic',
 'calibration_id': 'default-v0', 'desired_jury_size': 5,
 'debate_enabled': True,
 'live_provider_ids': [7 entries across 7 families], ...}
```

Integration test with a flawed artifact:

- `jury.n_jurors` ≥ 3, spanning `>=3` families.
- `jury.actual_consensus` ∈ [0, 1] (not null).
- `axes[0].components` contains entries from `logical-0`, `logical-1`,
  `logical-2`.
- `verdict.label_probabilities` visibly non-uniform.

---

## Credits

Behavioral guidelines adapted from project-level `CLAUDE.md`. Pipeline
architecture per the internal design (v0.4) and deploy (v5) specs. None
of these files are included in this repository.
