# Runbook: Cost overrun

Alerts: `VerdictCostP95AboveTarget` (ticket),
`TenantDailyCostCapNearExhaustion` (ticket),
`TenantDailyTokenCapExhausted` (page).
Source: `config/alerts/cost_budgets.yaml`.

## Symptom

- p95 cost-per-verdict above profile target on a given profile, or
- Tenant at 85% of daily USD cap, or
- Tenant exceeded daily token cap.

## Diagnose

```bash
# Current cost per verdict per profile
curl -s localhost:9464/metrics | grep judge_verdict_cost_usd

# Tenant daily spend
curl -s localhost:9464/metrics | grep judge_tenant_daily

# Top cost-drivers
python scripts/shadow_compare.py --cost-breakdown --window 1h

# Debate-round explosion?
curl -s localhost:9464/metrics | grep judge_debate_rounds
```

## Mitigate

1. **Runaway debate loop.** Per-verdict token cap = 2× profile SLO
   should already have hard-stopped. Check
   `judge_abstention_reason_count{reason="budget_exhausted"}`; if it's
   NOT firing while cost is burning, that is a BUG — page `@judge-oncall`.
2. **Tenant at 85%.** Notify tenant owner; confirm whether to raise the
   cap (`TENANT_<id>_USD_CAP_DAILY`) or let it exhaust.
3. **Tenant exceeded.** Further judge() calls from this tenant are
   blocked for the remainder of the UTC day.
4. **p95 > target profile-wide.** Likely cause: a provider switched
   pricing or a router fallback chain is landing on an expensive model.
   Inspect `judge_provider_cost_per_call{provider_id,model_id}` and
   tune `config/providers.yaml::routing`.

## Recover

- Cost overruns do NOT invalidate verdicts — they are an operational
  concern, not a correctness concern.
- After tuning routing, reload via SIGHUP; verify p95 returns under
  target within 15 min.

## Escalate

- Page on token-cap exhaustion: `@judge-oncall`
- Ticket on cost-target breach: `@judge-oncall` + cost owner
