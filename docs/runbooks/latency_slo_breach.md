# Runbook: Latency SLO breach

Alerts: `JudgeLatencyFastBurn` (page), `JudgeLatencySlowBurn` (ticket).
Source: `config/alerts/slo_latency.yaml`.

## Symptom

Fast burn: error budget for p95 latency consumed >2%/1h AND >5%/6h on a
given profile.

Slow burn: >10%/1d AND >10%/3d on a given profile.

## Diagnose

```bash
# /metrics is served by the MCP server (add the bearer header if auth is on).
# judge_latency_error_budget_burn_* is registered but not recorded yet
# (docs/GETTING_STARTED.md §9); judge_verifier_latency_seconds is.
# Which profile is burning?
curl -s localhost:8085/metrics | grep judge_latency_error_budget_burn

# Which verifier dominates p95?
curl -s localhost:8085/metrics | grep judge_verifier_latency_seconds | sort

# Any open verifier circuit breakers? (logged as `circuit_breaker_open`)
grep circuit_breaker_open /var/log/judge/*.log | tail

# Recent verdicts for the affected profile
tail -n 100 /var/log/judge/audit.jsonl | jq -r 'select(.verdict.profile=="<profile>") | [.elapsed_ms, .verifiers_tripped] | @tsv'
```

## Mitigate

1. **Circuit breaker open on a provider.** Rotate that model out of the
   capability class in `config/providers.yaml::routing`. Reload via
   SIGHUP; verify with drift-probe metric.
2. **Verifier regression.** Identify via per-verifier p95 histogram;
   roll back the verifier version using the last green tag.
3. **Budget pressure from debate escalation.** Check
   `jury.intensity` / debate transcripts in recent verdicts; if DDCR is over-firing, tighten the
   dispute-band threshold in the calibration artifact (requires
   `scripts/rollout_calibration.py`).
4. **Autoscaler lag.** Scale up the judge deployment manually via the
   platform's HPA override.

## Escalate

- Page: `@judge-oncall`
- After 30 min unresolved: `@platform-oncall`
- If provider-side: open ticket with the provider; quarantine the model
  via `DRIFT_AUTO_QUARANTINE=true` + restart the drift probe.
