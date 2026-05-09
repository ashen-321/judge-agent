# Runbook: Error-rate SLO breach

Alerts: `JudgeErrorRateFastBurn` (page), `JudgeErrorRateSlowBurn`
(ticket). Source: `config/alerts/slo_error_rate.yaml`.

## Symptom

Verdict emission is failing or returning degraded results at a rate
above the SLO budget.

## Diagnose

```bash
# Current error breakdown
curl -s localhost:9464/metrics | grep judge_verdict_error_total

# By error class
curl -s localhost:9464/metrics | grep judge_verdict_error_total | \
  awk -F'[{}]' '{print $2}' | sort | uniq -c | sort -rn

# Hash-chain integrity
python scripts/audit_chain_check.py --tail 1000

# Recent stack traces
grep -E 'Traceback|ERROR' /var/log/judge/*.log | tail -100
```

## Mitigate

1. **Calibration artifact missing / signature mismatch.** Pod fails
   readiness. Roll back to the previous artifact via
   `scripts/rollout_calibration.py --rollback` (instant one-line flip;
   prior artifact is hot for 48h).
2. **KMS unreachable.** Verdicts are emitting `calibration_missing`.
   Check IAM role + VPC endpoint for KMS; verify with
   `aws kms describe-key`.
3. **Disclosure redactor mismatch.** Field-visibility property test
   failing → hold all promotions via
   `/admin/hold-promotions`; verify `config/disclosure.yaml` against
   `schemas/verdict.py`.
4. **Provider cascade.** Most errors trace to one provider family →
   quarantine via `DRIFT_AUTO_QUARANTINE=true`.

## Escalate

- Page: `@judge-oncall`
- For KMS/IAM: `@security-oncall`
