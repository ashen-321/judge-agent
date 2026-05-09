# Judge Agent (v0.5, v5-deploy)

Production-grade judge that appraises open-ended LLM-agent outputs on the
four properties and eight axes defined in `judge_agent_design_4.md` (v0.4).

**Deployable** here means: an on-call engineer can run it, an auditor can
replay a verdict, a compliance reviewer can trace a decision end-to-end,
and a cost owner can cap runaway spend.

## Layout

See `judge_agent_deplyoy_4.md` §REPO LAYOUT. Everything under `/path/to/judge-agent/`.

## Install

```bash
uv pip install -e .[dev]
# or: pip install -e .[dev]
```

## Run a single verdict (dev)

```bash
cp env.sample .env
export JUDGE_CALIBRATION_ID=cal-bootstrap-v0
python -m judge.orchestrator --profile standard_research --artifact examples/artifact.json
```

## Calibrate

```bash
python scripts/calibrate.py --raw config/calibration/raw/ --out config/calibration/
```

## Roll out a new calibration artifact (blue/green, no pod restart)

```bash
python scripts/rollout_calibration.py --new cal-2026-q3 --canary-window 15m
```

## Replay a verdict

```bash
python scripts/replay_verdict.py <verdict_hash>
```

## Stages

v1 ships Stages 1–5 of design §9 end-to-end. Profiles `quick_screen`,
`standard_research`, `engineering` are enabled; `math_proof` and
`safety_critical` are feature-flagged and gated on Stage-5 exit.

## Invariants (non-negotiable)

1. Evidence ledger is the source of truth. Prose is rendered from the
   claim graph, never authored over it.
2. Every numeric threshold in the decision path is learned.
3. Dual conformal layers always emitted (regression + APS/RAPS).
4. Shadow ACI always runs in parallel with split-CP.
5. Circuit breakers degrade, never fail.
6. No network at verify time.
7. Hash-chained signed verdicts (KMS-backed ECDSA-P256).

## Docs

- `docs/ACCEPTANCE.md` — performance-target proofs on canary.
- `docs/DEPLOYMENT.md` — topology, scaling, rollout.
- `docs/THREATS.md` — threat model.
- `docs/DISCLOSURE.md` — per-tier field visibility.
- `docs/GLOSSARY.md` — uncertainty terms.
- `docs/runbooks/` — one per release-gate / SLO breach.
