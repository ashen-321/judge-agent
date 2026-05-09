# Deployment Topology (v5)

Per `judge_agent_deplyoy_4.md §OPERATIONS`.

## Service topology

### Stages 1–3 (MVP)

Single service binary with in-process verifiers. One container, one
process, one pod. Horizontal scaling by ingress RPS.

```
[Ingress]──▶[judge pod (1..N)]──▶[Provider SDKs]
                │
                ├─▶[Audit log (JSONL on replicated FS)]
                ├─▶[Response cache (JSONL, KMS-encrypted)]
                └─▶[Calibration artifact (blob store, KMS-signed)]
```

### Stage 5+

Sandbox, NLI, and SMT solvers split into dedicated pods behind internal
service addresses. NLI uses a GPU pod from Stage 4+; Stages 1–3 use
Bedrock-hosted NLI.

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

Run via `scripts/rollout_calibration.py` only. Procedure per
`judge_agent_deplyoy_4.md §OPERATIONS`:

1. New artifact lands in `config/calibration/<id>/` with KMS signature.
2. `scripts/rollout_calibration.py --new <id>`:
   a. validates signature
   b. runs pre-reload §A.5/§B.9/§C.9 invariants
   c. 15-minute canary soak in a shadow pod
   d. shadow-mode 7-day coverage check within ±2pp of target
3. SIGHUP or sidecar watcher swaps the active `calibration_set_id` with
   no pod restart.
4. Previous artifact remains hot for 48h for instant rollback
   (single env-flag flip).
5. Manual artifact swaps are a policy violation.

## Rollout (code)

Standard blue/green deployment. Shadow mode eval runs the new release
alongside the previous on production traffic; promotion requires
non-regression on canary + improvement on stage exit metric.

## Health checks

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

All numbers **REFERENCE ONLY**; re-tune after Stage 4 produces real
distributions.

## Observability endpoints

- `/metrics` — Prometheus text exposition (port `PROMETHEUS_PORT=9464`)
- OTLP tracing — endpoint from `OTEL_EXPORTER_OTLP_ENDPOINT`
- Structured JSON logs to stdout

## Secrets

- All via environment; never in-file.
- KMS key id via IAM; rotation every 90 days; verify-only retention 2
  rotation windows.
- Provider credentials per `.env.example` keys; tenant caps via
  `TENANT_<id>_*` env vars.

## Failure modes

| Failure | Behavior |
|---|---|
| Provider 429 / 5xx | Router rotates fallback chain; circuit breaker opens after threshold |
| Calibration signature mismatch | Hard abort — pod fails readiness |
| KMS unreachable | Verdicts emit with `calibration_missing` abstention; audit alerts page |
| Per-verdict cost cap | Abstains with `budget_exhausted` reason |
| Tenant daily cap | 429-equivalent to the submitting tenant only |
| Sandbox disallowed syscall | Verifier returns `degraded=true`; axis reliability lowered |
| NLI pod down | Semantic-entropy falls back to string-canonicalization (§C.8) |

Every failure mode has a runbook in `docs/runbooks/`.
