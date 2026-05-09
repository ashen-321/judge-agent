# Runbook: Calibration regression / gate breach

Alerts: `CanaryECERegression` (page, auto-hold promotions),
`CanaryCoverageDrift` (page), `ACIShadowDrift7d` (ticket → switch
quantile), `AgreementInvariantBreach` (page).
Source: `config/alerts/calibration_gates.yaml`.

## Symptom

- Canary ECE regressed by >1.5pp over baseline, or
- CP coverage drifted >2pp from nominal, or
- Shadow-ACI drifted >2pp over 7 days, or
- §A.5 / §5.1b agreement invariant failing on >5% of canary.

## Diagnose

```bash
# Current vs baseline
curl -s localhost:9464/metrics | grep judge_canary_ece_debiased
curl -s localhost:9464/metrics | grep judge_canary_cp_coverage
curl -s localhost:9464/metrics | grep judge_shadow_aci

# Which axis is drifting?
curl -s localhost:9464/metrics | grep judge_axis_ece_debiased

# Which canary items failed the invariant?
python scripts/canary_eval.py --verbose --failures-only
```

## Mitigate

1. **Auto-hold promotions is already engaged** (`hold_promotions` label
   on the alert). Do not promote a new release until cleared.
2. **ACI drift 7d → switch quantile.** The monitor.py path auto-switches
   to ACI quantile + triggers recalibration. Verify
   `judge_cp_quantile_source == "aci"`; if not, manually flip via
   `/admin/calibration/switch-quantile aci`.
3. **If debiased ECE regressed.** Check whether the input distribution
   has shifted (`judge_ood_flag_rate`); if so, expected — acquire more
   calibration data and re-fit. Monitor.py should have already scheduled
   a recalibration job.
4. **If agreement invariant breach is localized to one axis.** The axis
   weight may have drifted; compare weighted-sum output vs ordinal head
   on the failing canary slice; likely a feature-schema mismatch on
   the ordinal head.

## Recover

- Roll forward: complete the recalibration job; promote new artifact via
  `scripts/rollout_calibration.py --new <id>`. The 15-minute canary soak
  must pass and 7-day shadow coverage must land within ±2pp before
  traffic cuts over.
- Roll back: `scripts/rollout_calibration.py --rollback` flips to the
  prior `calibration_set_id` instantly (kept hot for 48h).

## Escalate

- Page: `@judge-oncall`
- For a new labeling-pipeline contamination suspicion: `@data-quality`
  + pause ingest.
