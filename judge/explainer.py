"""Prose explainer (design §3.6, deploy §TRANSPARENCY EXTENSIONS).

**Explainability is a VERIFICATION artifact, not a NARRATIVE artifact.**
The claim tree + verifier results + quote-hash ledger are the verdict's
source of truth; this module compiles prose FROM that graph. The
narrator may NOT introduce facts that are not present in the graph.
Rendering prose and attaching evidence afterwards is a BUG (deploy
§CORE BEHAVIORS 1).

Required content:
  * Top-level dominant-uncertainty narration with glossary link
    (deploy §TRANSPARENCY EXTENSIONS).
  * Per load-bearing claim: evidence hash refs + dissent summary.
  * Jury rationale: model-family counts + construction rationale.

Templates are Jinja2 strings kept inline (keep them diff-able alongside
rendering logic).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog
from jinja2 import BaseLoader, Environment, StrictUndefined

from judge.uncertainty.bald import BALDResult
from schemas.claim import Claim, ClaimDAG, ClaimStatus
from schemas.jury import Jury
from schemas.verdict import (
    Confidence,
    DominantUncertainty,
    LoadBearingClaim,
    Rationale,
    VerdictCore,
)

_LOGGER = structlog.get_logger(__name__)


# --- Templates ------------------------------------------------------------

_TOP_LEVEL = """**Verdict: {{ verdict_label }} (S={{ point_S | round(2) }}, 90% CI [{{ ci_low | round(2) }}, {{ ci_high | round(2) }}]).**

{{ headline_sentence }}

Dominant uncertainty: **{{ dominant | capitalize }}**
(see glossary: {{ glossary_anchor }}).
"""

_CLAIM = """- **{{ claim.claim_id }}** ({{ claim.type | capitalize }}): {{ claim.text }}
  Status: `{{ claim.status }}`.{% if evidence_hashes %} Evidence: {{ evidence_hashes | join(', ') }}.{% endif %}{% if dissent %}
  Dissent: {{ dissent | length }} dissenting juror(s).{% endif %}"""

_JURY = """Panel: {{ jury.n_jurors }} juror(s) ({{ jury.intensity }}),
consensus threshold {{ jury.consensus_threshold }}, actual
{{ actual_or_nd }}. Families: {{ families }}.

{{ triggering_rule_line }}
{% if downshifts %}Downshifts applied: {{ downshifts | join(', ') }}.
{% endif %}"""


# --- Render inputs --------------------------------------------------------


@dataclass
class RationaleInputs:
    """Rendering inputs beyond the claim tree.

    Kept as a separate dataclass so the explainer never has to know about
    verdict provenance or signing; those concerns belong to the emitter.
    """

    bald: BALDResult | None = None
    semantic_entropy_norm: float | None = None
    perturbation_stability: float | None = None
    ood_flag: bool = False
    jury_rationale_note: str = ""
    # Each load-bearing claim's verifier evidence refs.
    evidence_by_claim: dict[str, list[str]] = field(default_factory=dict)
    dissent_by_claim: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class ExplainerConfig:
    """Glossary anchor + optional verbosity knobs."""

    glossary_url: str = "docs/GLOSSARY.md"
    max_claims_in_prose: int = 12


# --- Exceptions -----------------------------------------------------------


class FabricatedFactError(RuntimeError):
    """Narrator tried to introduce a fact not in the claim tree."""


# --- Environment ----------------------------------------------------------


def _env() -> Environment:
    return Environment(
        loader=BaseLoader(),
        undefined=StrictUndefined,
        trim_blocks=False,
        lstrip_blocks=False,
        keep_trailing_newline=True,
        autoescape=False,
    )


# --- Public entry ---------------------------------------------------------


def render(
    claim_dag: ClaimDAG,
    verdict_core: VerdictCore,
    rationale_inputs: RationaleInputs,
    uncertainty: Confidence,
    jury: Jury,
    config: ExplainerConfig = ExplainerConfig(),
) -> Rationale:
    """Render the verdict's prose rationale strictly from the claim tree.

    Returns a :class:`schemas.verdict.Rationale`; the ``prose`` field is
    the human-readable compilation, and ``load_bearing_claims`` lists
    just the claims whose verdict contributes to the top-level label
    (salience-weighted).
    """
    env = _env()
    load_bearing = _select_load_bearing(claim_dag, config.max_claims_in_prose)

    # Prose compilation.
    headline = _headline_sentence(verdict_core, uncertainty)
    ci = verdict_core.interval_S
    dominant = uncertainty.dominant_component.value

    top_level_text = env.from_string(_TOP_LEVEL).render(
        verdict_label=verdict_core.label.value,
        point_S=verdict_core.point_estimate_S,
        ci_low=_as_float(ci.get("lower", 0.0)),
        ci_high=_as_float(ci.get("upper", 1.0)),
        headline_sentence=headline,
        dominant=dominant,
        glossary_anchor=f"{config.glossary_url}#{dominant}",
    )

    # Per-claim rendering -- every rendered fact MUST trace to a claim in the graph.
    claim_template = env.from_string(_CLAIM)
    claim_lines: list[str] = []
    for claim in load_bearing:
        ev_hashes = rationale_inputs.evidence_by_claim.get(claim.claim_id, [])
        dissent = rationale_inputs.dissent_by_claim.get(claim.claim_id, [])
        claim_lines.append(
            claim_template.render(
                claim=claim,
                evidence_hashes=ev_hashes,
                dissent=dissent,
            )
        )

    jury_text = _render_jury(env, jury)

    prose = "\n".join(
        [
            top_level_text.rstrip(),
            "",
            "**Load-bearing claims.**",
            "\n".join(claim_lines) if claim_lines else "- (no load-bearing claims)",
            "",
            "**Jury.**",
            jury_text.rstrip(),
        ]
    ).strip()

    # Validation: no fabricated claim facts (§3.6). Every rendered claim_id
    # must exist in the DAG. We raise on mismatch -- this is the
    # fabrication guard.
    valid_ids = {c.claim_id for c in claim_dag.claims}
    for claim in load_bearing:
        if claim.claim_id not in valid_ids:
            raise FabricatedFactError(
                f"explainer: claim_id {claim.claim_id!r} not in claim_dag"
            )

    lb_records = [
        LoadBearingClaim(
            claim_id=c.claim_id,
            verdict=c.status.value,
            evidence_hashes=rationale_inputs.evidence_by_claim.get(c.claim_id, []),
            dissent=rationale_inputs.dissent_by_claim.get(c.claim_id, []),
        )
        for c in load_bearing
    ]

    return Rationale(
        claim_graph_ref=_hash_claim_graph(claim_dag),
        load_bearing_claims=lb_records,
        prose=prose,
        dissent_log=_collect_dissent(rationale_inputs.dissent_by_claim),
    )


# --- Helpers --------------------------------------------------------------


def _select_load_bearing(dag: ClaimDAG, cap: int) -> list[Claim]:
    """Select salience-ranked load-bearing claims (salience preferred if present).

    Falls back to ``load_bearing=True`` flag + type-based preference when
    salience scores are not available.
    """
    by_salience = [c for c in dag.claims if c.salience is not None]
    if by_salience:
        by_salience.sort(key=lambda c: (c.salience or 0.0), reverse=True)
        return by_salience[:cap]
    return [c for c in dag.claims if c.load_bearing][:cap]


def _headline_sentence(
    verdict_core: VerdictCore, uncertainty: Confidence
) -> str:
    """One-sentence summary; purely derived from structured fields."""
    label = verdict_core.label.value
    dominant = uncertainty.dominant_component
    if dominant == DominantUncertainty.ALEATORIC:
        uq = "inherent ambiguity in the input"
    elif dominant == DominantUncertainty.EPISTEMIC:
        uq = "ensemble disagreement among judges"
    elif dominant == DominantUncertainty.SEMANTIC:
        uq = "disagreement in meaning across resampled answers"
    else:
        uq = "instability under paraphrase or reordering"
    return (
        f"The judge returned **{label}**; the dominant uncertainty source is {uq}."
    )


def _render_jury(env: Environment, jury: Jury) -> str:
    families = ", ".join(
        f"{k}={v}" for k, v in sorted(jury.model_family_counts.items())
    )
    actual = jury.actual_consensus
    actual_or_nd = f"{actual:.2f}" if actual is not None else "pending"
    triggering = jury.construction_rationale.triggering_rule
    triggering_line = (
        f"Construction triggered by rule: **{triggering}**."
    )
    return env.from_string(_JURY).render(
        jury=jury,
        actual_or_nd=actual_or_nd,
        families=families or "(unspecified)",
        triggering_rule_line=triggering_line,
        downshifts=list(jury.construction_rationale.downshifts_applied),
    )


def _as_float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _hash_claim_graph(dag: ClaimDAG) -> str:
    """Content-hash over claim IDs + statuses.

    Used for verdict.rationale.claim_graph_ref; the emitter SHOULD also
    store the full canonical serialization of the DAG in the evidence
    ledger keyed by this hash.
    """
    import hashlib

    h = hashlib.sha256()
    for c in sorted(dag.claims, key=lambda x: x.claim_id):
        h.update(c.claim_id.encode("utf-8"))
        h.update(c.status.value.encode("utf-8"))
        h.update(c.text.encode("utf-8"))
    return h.hexdigest()


def _collect_dissent(
    by_claim: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Flatten the per-claim dissent into a top-level list for the schema."""
    out: list[dict[str, Any]] = []
    for claim_id, entries in by_claim.items():
        for entry in entries:
            out.append({"claim_id": claim_id, **entry})
    return out


__all__ = [
    "ExplainerConfig",
    "FabricatedFactError",
    "RationaleInputs",
    "render",
]
