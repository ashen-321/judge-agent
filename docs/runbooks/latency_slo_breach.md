# Runbook: Latency SLO breach

Alerts: `JudgeLatencyFastBurn` (page), `JudgeLatencySlowBurn` (ticket).
Source: `config/alerts/slo_latency.yaml`.

## Symptom

Fast burn: error budget for p95 latency consumed >2%/1h AND >5%/6h on a
given profile.

Slow burn: >10%/1d AND >10%/3d on a given profile.

## Diagnose

```bash
# Which profile is burning?
curl -s localhost:9464/metrics | grep judge_latency_error_budget_burn

# Which verifier dominates p95?
curl -s localhost:9464/metrics | grep verifier_latency | sort

# Is a provider backing up (fallback-chain hits)?
curl -s localhost:9464/metrics | grep provider_router_fallback_count

# Any open circuit breakers?
curl -s localhost:9464/metrics | grep provider_circuit_breaker_open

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
   `judge_debate_rounds_histogram`; if DDCR is over-firing, tighten the
   dispute-band threshold in the calibration artifact (requires
   `scripts/rollout_calibration.py`).
4. **Autoscaler lag.** Scale up the judge deployment manually via the
   platform's HPA override.

## Escalate

- Page: `@judge-oncall`
- After 30 min unresolved: `@platform-oncall`
- If provider-side: open ticket with the provider; quarantine the model
  via `DRIFT_AUTO_QUARANTINE=true` + restart the drift probe.
