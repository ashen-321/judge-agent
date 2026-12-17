# Runbook: Error-rate SLO breach

Alerts: `JudgeErrorRateFastBurn` (page), `JudgeErrorRateSlowBurn`
(ticket). Source: `config/alerts/slo_error_rate.yaml`.

## Symptom

Verdict emission is failing or returning degraded results at a rate
above the SLO budget.

## Diagnose

```bash
# /metrics is served by the MCP server (add the bearer header if auth is on).
# Verifier error breakdown
curl -s localhost:8085/metrics | grep judge_verifier_errors_total

# By error class
curl -s localhost:8085/metrics | grep judge_verifier_errors_total | \
  awk -F'[{}]' '{print $2}' | sort | uniq -c | sort -rn

# Hash-chain integrity (returns (ok, records_checked, first_bad_hash))
python -c "from judge.observability.audit_log import AuditLog, JSONLAuditLog; \
  print(AuditLog(JSONLAuditLog()).verify_chain())"

# Recent stack traces
grep -E 'Traceback|ERROR' /var/log/judge/*.log | tail -100
```

## Mitigate

1. **Calibration artifact missing / signature mismatch.** Pod fails
   readiness. Roll back to the previous artifact via
   `scripts/rollout_calibration.py --rollback` (instant one-line flip;
   prior artifact is hot for 48h), then set `JUDGE_CALIBRATION_ID` to
   the reported `active_id` and reload; see `docs/DEPLOYMENT.md`.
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
