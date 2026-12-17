# Runbook: Calibration regression / gate breach

Alerts: `CanaryECERegression` (page, auto-hold promotions),
`CanaryCoverageDrift` (page), `ACIShadowDrift7d` (ticket → switch
quantile), `AgreementInvariantBreach` (page).
Source: `config/alerts/calibration_gates.yaml`.

## Symptom

- Canary ECE regressed by >1.5pp over baseline, or
- CP coverage drifted >2pp from nominal, or
- Shadow-ACI drifted >2pp over 7 days, or
- Agreement invariant (`|top_p_ord - σ(S_λ)| ≤ 0.15`, part of the A.5
  ordinal-head invariants) failing on >5% of canary.

## Diagnose

```bash
# /metrics is served by the MCP server (add the bearer header if auth is on).
# The canary / CP / shadow-ACI gauges are registered but not recorded yet
# (docs/GETTING_STARTED.md §9); canary_eval below is the live check.
# Current vs baseline
curl -s localhost:8085/metrics | grep judge_canary_ece_debiased
curl -s localhost:8085/metrics | grep judge_canary_cp_coverage
curl -s localhost:8085/metrics | grep judge_shadow_aci

# Class-wise ECE
curl -s localhost:8085/metrics | grep judge_canary_ece_classwise

# Which canary items failed the invariant? (prints one FAIL line per fixture)
python -m scripts.canary_eval --fixtures tests/canary/fixtures/ --report canary_report.json
```

## Mitigate

1. **Auto-hold promotions is already engaged** (`hold_promotions` label
   on the alert). Do not promote a new release until cleared.
2. **ACI drift 7d → switch quantile.** `judge/calibration/monitor.py::check_triggers`
   reports the switch-to-ACI-quantile + recalibration trigger; acting on
   it is the caller's job (no quantile-switch metric or admin endpoint
   exists in the repo yet).
3. **If debiased ECE regressed.** Check whether the input distribution
   has shifted (input-embedding shift trigger in `monitor.py`); if so,
   expected — acquire more calibration data and re-fit.
4. **If agreement invariant breach is localized to one axis.** The axis
   weight may have drifted; compare weighted-sum output vs ordinal head
   on the failing canary slice; likely a feature-schema mismatch on
   the ordinal head.

## Recover

- Roll forward: complete the recalibration job; promote new artifact via
  `scripts/rollout_calibration.py --new <id>` (verifies the signature and
  records the new active id; it runs no canary slice, so gate on
  `scripts/canary_eval.py` first, and the 7-day shadow coverage check is
  not automated; see `docs/DEPLOYMENT.md`). Then set
  `JUDGE_CALIBRATION_ID=<id>` and reload the server.
- Roll back: `scripts/rollout_calibration.py --rollback` flips the
  recorded active id back to the prior `calibration_set_id` (while it is
  within its 48h hot retention); set `JUDGE_CALIBRATION_ID` to it and
  reload.

## Escalate

- Page: `@judge-oncall`
- For a new labeling-pipeline contamination suspicion: `@data-quality`
  + pause ingest.
