# Runbook: Provider drift detected

Alerts: `ProviderDriftDetected` (ticket, optional auto-quarantine),
`ProviderDriftProbeStale` (page).
Source: `config/alerts/provider_drift.yaml`.

## Symptom

`ProviderDriftDetected`: Levenshtein + embedding distance on canonical
prompt exceeds threshold on a registered model.

`ProviderDriftProbeStale`: drift-probe has not run in >20 minutes.

## Diagnose

```bash
# Which models drifted?
curl -s localhost:9464/metrics | grep judge_provider_drift_distance

# Last probe time per model
curl -s localhost:9464/metrics | grep judge_provider_drift_probe_last_ts

# Probe the model manually
python scripts/drift_report.py --model <model_id> --one-shot

# Is the model quarantined?
python -c "from judge.providers.router import Router; \
  r = Router.from_config('config/providers.yaml'); \
  print(r.quarantined_models)"
```

## Mitigate

**ProviderDriftDetected:**

1. Confirm drift via `scripts/drift_report.py --model <id> --one-shot`.
2. If `DRIFT_AUTO_QUARANTINE=true`, the model is already out of rotation
   — verify with the router snippet above.
3. If `DRIFT_AUTO_QUARANTINE=false`, quarantine manually:
   `/admin/provider/quarantine <model_id>`.
4. Investigate root cause with the provider (they may have rolled a new
   revision). Update `config/providers.yaml` with the new model-id +
   baseline canonical-prompt response when cleared.

**ProviderDriftProbeStale:**

1. Check `judge/providers/drift_check.py` thread health — logs should
   show a heartbeat every `DRIFT_PROBE_INTERVAL_SECONDS`.
2. If thread died: rolling-restart the judge deployment.
3. If a provider endpoint is unreachable: check VPC / DNS; fall back to
   the next in the chain.

## Recover

- Quarantined models are skipped by the router; existing traffic reroutes
  via fallback chains without incident.
- On clearance, remove from quarantine:
  `/admin/provider/clear-quarantine <model_id>`.

## Escalate

- Ticket: `@judge-oncall` + provider-relations owner
- Page on stale probe: `@judge-oncall`
