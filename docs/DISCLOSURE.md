# Disclosure Policy (v5)

Per `judge_agent_deplyoy_4.md §TRUST / §TRANSPARENCY EXTENSIONS`.
Configured in `config/disclosure.yaml`; enforced by
`judge/verdict/disclosure.py::DisclosureRedactor`.

## Three tiers

| Tier | Audience | Why this tier exists |
|---|---|---|
| submitter | The user who submitted the artifact | Needs the verdict, rationale, remediations, and enhancements — but not the operator-level audit. |
| operator | SRE / on-call / judge-team engineer | Needs panel detail, dissent, jury construction rationale, signatures. |
| auditor | Compliance / legal / external audit | Needs end-to-end traceability incl. response-cache refs and pre-redaction hash. |

## Per-field visibility

Full spec is version-controlled in `config/disclosure.yaml`. Summary
table (spec wins on conflict):

| Field | submitter | operator | auditor |
|---|---|---|---|
| `verdict.*` | ✅ | ✅ | ✅ |
| `confidence.*` | ✅ | ✅ | ✅ |
| `rationale.prose` | ✅ | ✅ | ✅ |
| `rationale.dissent_log` | — | ✅ | ✅ |
| `rationale.load_bearing_claims` | — | ✅ | ✅ |
| `rationale.claim_graph_ref` | — | ✅ | ✅ |
| `remediation`, `enhancements` | ✅ | ✅ | ✅ |
| `abstention.*` | ✅ | ✅ | ✅ |
| `jury.n_jurors`, `intensity`, `consensus_threshold`, `actual_consensus` | — | ✅ | ✅ |
| `jury.model_ids`, `model_family_counts`, `diversity_score` | — | ✅ | ✅ |
| `jury.construction_rationale` | — | ✅ | ✅ |
| `provenance.calibration_set_id`, `code_version`, `verdict_hash` | ✅ | ✅ | ✅ |
| `provenance.prev_hash` | — | ✅ | ✅ |
| `provenance.signature` | — | ✅ | ✅ |
| `provenance.retrieval` | — | ✅ | ✅ |
| `provenance.submission` | — | ✅ | ✅ |
| `provenance.provider_response_cache_ref` | — | — | ✅ |
| `provenance.pre_redaction_artifact_hash` | — | — | ✅ |
| `disclosure_level`, `redactions_applied` | ✅ | ✅ | ✅ |

## Disclosure envelope

Every emitted verdict stamps:

- `disclosure_level`: one of `submitter | operator | auditor`.
- `redactions_applied`: list of dotted field paths masked for this tier.

**Consumer contract:** if a field appears in `redactions_applied`, treat
it as **absent**, not null. This prevents "null value is evidence of
hidden data" leaks.

## Tenant overrides

`config/disclosure.<tenant_id>.yaml` can further hide fields for a given
tenant. Overrides **cannot**:

- widen the auditor tier,
- hide any field declared visible to the `submitter` tier,
- expose any field the base spec hides at the `submitter` tier.

Enforced by `DisclosureRedactor`; unit-tested in
`tests/unit/test_disclosure.py` with a property-based fuzzer.

## Abstention transparency

Abstention messages are rendered via Jinja2 templates in
`config/abstention_templates/*.j2`, keyed by the closed enum
`AbstentionReason`. The submitter always sees `abstention.rendered`; the
full reason enum and any numeric context (e.g., `N_eff`, `ood_score`) are
visible per the spec.

## Jury transparency

- `jury.construction_rationale` explains why the panel has this shape.
- `jury.model_family_counts` exposes family diversity.
- Homogeneous panels (any family > 50% of jurors) are a build-fail
  (`HomogeneousJuryError`).

## Rationale narration

- Prose is rendered from the claim tree only — never authored over it.
- Must state dominant uncertainty component using
  `confidence.dominant_component`.
- Glossary links to `docs/GLOSSARY.md#<anchor>`.
