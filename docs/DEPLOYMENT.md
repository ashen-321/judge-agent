# Deployment Topology

Target production topology, rollout procedure, and failure behavior.
Where a part of this is not implemented in the repo yet, it is called out.

## Service topology

### Single-service topology

Single service binary with in-process verifiers. One container, one
process, one pod. Horizontal scaling by ingress RPS.

```
[Ingress]──▶[judge pod (1..N)]──▶[Provider SDKs]
                │
                ├─▶[Audit log (JSONL on replicated FS)]
                ├─▶[Response cache (JSONL, KMS-encrypted)]
                └─▶[Calibration artifact (blob store, KMS-signed)]
```

### Split topology (planned)

Sandbox, NLI, and SMT solvers split into dedicated pods behind internal
service addresses, with NLI on a GPU pod. No concrete NLI client ships in
the repo (`NLIClient` is a protocol in `judge/uncertainty/semantic_entropy.py`);
without one, semantic entropy uses its string-canonicalization fallback. Only `LocalSubprocessSandbox` is runnable today;
`GVisorSandbox` and `FirecrackerSandbox` in `judge/verifiers/sandbox.py`
are stubs that raise `NotImplementedError`.

```
                            ┌─▶[SMT solver pod]
[Ingress]──▶[judge pod]─────┼─▶[Sandbox pod (gVisor/Firecracker)]
                            └─▶[NLI pod (GPU)]
```

## Autoscaling signal

`ingress_rps × profile_weighted_token_estimate`. Horizontal Pod Autoscaler
target: keep p95 latency within profile SLO. Token estimate from
`config/profiles/*.yaml::slo.token_budget`.

Back-pressure to ingress when pod concurrency saturation ≥ 85%.

## Stateful components

| Component | Backend | Replication | Backup |
|---|---|---|---|
| Audit log | Append-only JSONL → S3 in prod | Cross-AZ replication | Daily snapshots; 1-year retention |
| Response cache | JSONL → S3/DynamoDB in prod | Cross-AZ | TTL per profile (7/30/365 days) |
| Calibration artifacts | Git-LFS → S3 blob; KMS-signed | Versioned bucket | Never-delete; blue/green |
| Tenant side table | RDS/DynamoDB | Multi-AZ | Daily snapshots |
| Signing keys | AWS KMS | KMS-managed | KMS-managed; rotation every 90d |

## Storage classes per target

| Target | Audit log | Response cache | Calibration | Side table |
|---|---|---|---|---|
| dev (local) | JSONL on disk | JSONL on disk + file-KMS | local dir | JSONL on disk |
| staging | S3 Standard + JSONL | S3 Standard + KMS | S3 versioned + KMS | DynamoDB |
| prod | S3 + DynamoDB replica | S3 + KMS | S3 versioned + KMS | DynamoDB |

## Rollout (calibration artifact)

Run via `scripts/rollout_calibration.py` only. The policy steps are
implemented in `judge/calibration/rollout.py` (`pre_reload_validation`,
`canary_soak`, `shadow_mode_coverage_check`, `SIGHUPReloader`, `rollout`);
the CLI's `--new` calls `rollout()`.

One calibration path everywhere: `$JUDGE_CALIBRATION_ROOT` (default
`./calibration`, which ships `default-v0`). `scripts/calibrate.py --out
<root>` writes `<root>/<id>/artifact.json` (canonical JSON plus the
signature) and keeps file KMS keys in `<root>/keys/`; the runtime loader,
`scripts/doctor.py` and `scripts/rollout_calibration.py` all read
`<root>/<id>/artifact.json`. `config/default.yaml::calibration.root` is
informational only and set to the same path.

1. `scripts/calibrate.py --out <root> --nli-revision <rev>` writes the
   new signed artifact under the calibration root as `<id>/`.
2. `scripts/rollout_calibration.py --new <id>`:
   a. validates the signature against `<root>/keys/` (`--keys`); unsigned
      or tampered artifacts abort with `SignatureMismatchError`
   b. runs the canary soak step. The CLI wires no canary runner, so this
      checks zero invariants; gate on `scripts/canary_eval.py` (exit 0)
      separately. The A.5/B.9/C.9 invariants (see `docs/ACCEPTANCE.md`)
      were already enforced by `scripts/calibrate.py`'s release gate
   c. on promotion, records `active_id`, `prev_id` and
      `hot_retention_until` (`--hot-retain`, default 48h) in
      `<root>/rollout_state.json`; `--dry-run` skips the write
   d. the 7-day shadow coverage check (`shadow_mode_coverage_check`) is
      not run by the CLI
3. The CLI does not touch the running server. Set
   `JUDGE_CALIBRATION_ID=<active_id>` and reload; no SIGHUP handler or
   sidecar watcher is installed by the bundled server yet, so today that
   means a restart.
4. `scripts/rollout_calibration.py --rollback` swaps `active_id` back to
   `prev_id` while it is within hot retention, then set
   `JUDGE_CALIBRATION_ID` the same way.
5. Manual artifact swaps are a policy violation.

## Rollout (code)

Standard blue/green deployment. Shadow mode eval runs the new release
alongside the previous on production traffic; promotion requires
non-regression on canary (`scripts/canary_eval.py` exit 0).

## Health checks

Target contract; no `/healthz` endpoint is implemented yet. Today use the
MCP server's `judge_status` tool and `python -m scripts.doctor`.

- Liveness: HTTP `/healthz` returns 200 on clean imports + signing-key
  reachable + calibration artifact loaded + signature valid.
- Readiness: all provider `health_check()` return OK within last 60s,
  drift probe within last 15 min.
- Drift probe: `providers/drift_check.py` every ≤15 minutes; auto-
  quarantines (if `DRIFT_AUTO_QUARANTINE=true`) on threshold breach.

## Capacity planning

| Profile | Median tokens/verdict | Verdicts/pod/min | Pods per 1k RPS |
|---|---|---|---|
| quick_screen | ~5k | ~300 | ~4 |
| standard_research | ~80k | ~5 | ~200 |
| engineering | ~120k | ~3 | ~300 |

All numbers **REFERENCE ONLY**; re-tune once real calibration data
produces real distributions.

## Observability endpoints

- `/metrics` — Prometheus text exposition served by the MCP server on its
  own port (`JUDGE_MCP_PORT`, default 8085), behind the bearer token when
  one is set. `PROMETHEUS_PORT` is not read. `judge()` records verdict
  latency, verdict/abstention counts, axis scores, jury agreement, and
  per-verifier latency/invocations/errors. Cost, tenant-cap, canary,
  conformal, shadow-ACI, drift and burn-rate metrics are registered but
  not recorded yet.
- OTLP tracing — endpoint from `OTEL_EXPORTER_OTLP_ENDPOINT`
- Structured JSON logs to stdout

## Secrets

- All via environment; never in-file.
- KMS key id via IAM; rotation every 90 days; verify-only retention 2
  rotation windows.
- Verdict signing is not wired: the bundled `judge.wiring` /
  `judge.wiring_anthropic` factories pass no `signer` or `audit_log` to
  `judge.emitter.emit()`, and no env/config switch enables it
  (`JUDGE_SIGNING_BACKEND` / `JUDGE_SIGNING_KEY_PATH` are read only by
  `scripts/doctor.py`). Signed verdicts need a custom wiring factory.
- Provider credentials per `env.sample` keys; tenant caps via
  `TENANT_<id>_TOKEN_CAP_DAILY` / `TENANT_<id>_USD_CAP_DAILY` env vars.

## Failure modes

| Failure | Behavior |
|---|---|
| Provider 429 / 5xx | Router rotates fallback chain; circuit breaker opens after threshold |
| Calibration signature mismatch | Hard abort — pod fails readiness |
| KMS unreachable | Verdicts emit with `calibration_missing` abstention; audit alerts page |
| Per-verdict cost cap | Abstains with `budget_exhausted` reason |
| Tenant daily cap | 429-equivalent to the submitting tenant only |
| Sandbox disallowed syscall | Verifier returns `degraded=true`; axis reliability lowered |
| NLI pod down | Semantic-entropy falls back to string-canonicalization (`sem_ent_method='string_fallback'`) |

Every failure mode has a runbook in `docs/runbooks/`.
