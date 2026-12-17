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
# /metrics is served by the MCP server (add the bearer header if auth is on).
# The drift gauges are registered but not recorded yet
# (docs/GETTING_STARTED.md §9); use scripts.drift_report below.
# Which models drifted?
curl -s localhost:8085/metrics | grep judge_provider_drift_distance

# Last probe time per model
curl -s localhost:8085/metrics | grep judge_provider_drift_probe_last_ts

# Drift rollup over recorded probes (default --probes-dir data/drift_probes)
python -m scripts.drift_report --probes-dir data/drift_probes

# Is the model quarantined? Router state is in-process only:
# Router.is_quarantined(provider_id) on the running router.
```

## Mitigate

**ProviderDriftDetected:**

1. Confirm drift via `python -m scripts.drift_report --probes-dir <dir>`.
2. If `DRIFT_AUTO_QUARANTINE=true`, the model is already out of rotation
   — verify with the router snippet above.
3. If `DRIFT_AUTO_QUARANTINE=false`, quarantine manually:
   `Router.quarantine(provider_id)` on the running router (no admin
   endpoint exists yet), or remove it from `config/providers.yaml::routing`.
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
