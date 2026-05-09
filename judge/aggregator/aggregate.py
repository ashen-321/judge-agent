"""Top-level aggregator (§5.1a + §5.1b + §5.2).

Ties salience, ESS/DS choice, and axis weighting into the canonical
`list[AxisScore]` produced for the Verdict emitter.

This file is intentionally pure-functional: it accepts a blackboard
view (verifier results grouped by axis) and a policy spec, and returns
axis scores plus metadata. The orchestrator binds it to the real
blackboard and calibration artifact.

NOTE on the "hard-gate sentinel": per spec §5.2 Tier 1, the aggregator
returns axis scores *and* a hard-gate flag. When any gate trips, the
downstream verdict head caps the label at `Likely_Flawed`. We surface
that via a sentinel in the returned dict (not in AxisScore directly,
to keep the schema clean) — the verdict head reads it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from judge.aggregator.dawid_skene import (
    DawidSkeneModel,
    DsParams,
    aggregate_logits as ds_aggregate,
)
from judge.aggregator.ess_scaling import (
    AggregationResult,
    EssParams,
    aggregate_logits as ess_aggregate,
)
from judge.aggregator.salience import (
    SalienceParams,
    adjacency_from_claim_graph,
    salience_reverse_pagerank,
)
from judge.aggregator.s_lambda import SLambdaResult, s_lambda_aggregate
from schemas.evidence import VerifierResult, VerifierStatus
from schemas.verdict import AxisScore

AXES_ORDER: tuple[
    Literal[
        "logical",
        "math",
        "grounding",
        "novelty",
        "feasibility",
        "fragility",
        "reproducibility",
        "risk",
    ],
    ...,
] = (
    "logical",
    "math",
    "grounding",
    "novelty",
    "feasibility",
    "fragility",
    "reproducibility",
    "risk",
)


@dataclass(frozen=True)
class AggregatorParams:
    """Per-call config: which aggregator to use and its knobs.

    - `kind`: "ess" or "dawid_skene".
    - `ess`: ESS-specific params; `sigma` is loaded from the calibration
      artifact and keyed per-axis.
    - `ds`: Dawid-Skene-specific params + fitted model (loaded alongside
      the artifact).
    - `prior_correct`: class prior P(H=1) per axis; loaded per-axis.
    - `hard_gates`: learned thresholds `{gate_logical, gate_math, gate_risk}`
      from `CalibrationArtifact.thresholds`.
    """

    kind: Literal["ess", "dawid_skene"] = "ess"
    ess: EssParams = field(default_factory=EssParams)
    ds: DsParams = field(default_factory=DsParams)
    ds_model: DawidSkeneModel | None = None
    prior_correct: float = 0.5  # seed only; learned value loaded from calibration artifact
    salience: SalienceParams = field(default_factory=SalienceParams)
    hard_gates: dict[str, float] = field(default_factory=dict)


@dataclass
class BlackboardView:
    """The subset of the blackboard the aggregator reads.

    - `verifier_results_by_axis`: {axis -> [VerifierResult, ...]}.
    - `claim_ids_by_axis`: {axis -> [claim_id, ...]} — claims whose
      scoring contributes to this axis.
    - `claim_graph_edges`: global [(dependent_id, depended_id), ...].
    - `axis_weights`: profile-driven weights summing to 1.
    - `axis_reliability_prior`: learned per-axis reliability prior r_i.
    - `axis_uncertainties`: per-axis u_i (from the uncertainty stack).
    - `claim_evidence`: {claim_id -> np.ndarray of channel log-LRs (ESS)
      or discretized channel outputs (DS)}.
    """

    verifier_results_by_axis: dict[str, list[VerifierResult]]
    claim_ids_by_axis: dict[str, list[str]]
    claim_graph_edges: list[tuple[str, str]]
    axis_weights: dict[str, float]
    axis_reliability_prior: dict[str, float]
    axis_uncertainties: dict[str, float]
    claim_evidence: dict[str, np.ndarray]


@dataclass
class AggregationOutput:
    """Return of `aggregate()` — axes + gate sentinel + secondary scores."""

    axes: list[AxisScore]
    s_point: float
    s_lambda_bundle: SLambdaResult
    hard_gate_tripped: bool
    hard_gate_reasons: list[str]
    aggregation_metadata: dict[str, Any]


def _posterior_per_claim(
    evidence: np.ndarray,
    prior: float,
    params: AggregatorParams,
) -> AggregationResult:
    """Dispatch ESS or DS for one claim's evidence."""
    if params.kind == "ess":
        return ess_aggregate(evidence, prior, params.ess)
    return ds_aggregate(evidence, prior, params.ds, model=params.ds_model)


def _salience_by_claim(
    claim_ids_all: list[str],
    edges: list[tuple[str, str]],
    params: SalienceParams,
) -> dict[str, float]:
    if not claim_ids_all:
        return {}
    adj = adjacency_from_claim_graph(claim_ids_all, edges)
    alpha = salience_reverse_pagerank(adj, params)
    return {cid: float(a) for cid, a in zip(claim_ids_all, alpha)}


def _axis_score_from_claims(
    claim_ids: list[str],
    posteriors: dict[str, float],
    salience: dict[str, float],
) -> tuple[float, int]:
    """Salience-weighted mean posterior per §5.1a."""
    if not claim_ids:
        return 0.0, 0
    num = 0.0
    den = 0.0
    for cid in claim_ids:
        a = salience.get(cid, 1.0)
        p = posteriors.get(cid, 0.0)
        num += a * p
        den += a
    if den <= 0:
        return 0.0, len(claim_ids)
    return num / den, len(claim_ids)


def _axis_score_interval(
    claim_posteriors: list[float],
    salience_weights: list[float],
) -> tuple[float, float] | None:
    """Approximate axis interval as min/max salience-weighted contributions."""
    if not claim_posteriors:
        return None
    arr = np.asarray(claim_posteriors, dtype=np.float64)
    sal = np.asarray(salience_weights, dtype=np.float64)
    total = float(sal.sum())
    if total <= 0:
        return (float(arr.min()), float(arr.max()))
    # Bounds: absolute min/max observed, clipped to [0, 1].
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 95))
    return (max(0.0, lo), min(1.0, hi))


def _check_hard_gates(
    axis_scores: dict[str, float],
    thresholds: dict[str, float],
    math_load_bearing: bool,
) -> tuple[bool, list[str]]:
    """Apply Tier-1 hard gates — cap label at Likely_Flawed on trip."""
    tripped = False
    reasons: list[str] = []
    gate_log = thresholds.get("gate_logical")
    gate_math = thresholds.get("gate_math")
    gate_risk = thresholds.get("gate_risk")
    if gate_log is not None and axis_scores.get("logical", 1.0) < gate_log:
        tripped = True
        reasons.append(f"logical<{gate_log:.3f}")
    if (
        math_load_bearing
        and gate_math is not None
        and axis_scores.get("math", 1.0) < gate_math
    ):
        tripped = True
        reasons.append(f"math<{gate_math:.3f}")
    if gate_risk is not None and axis_scores.get("risk", 1.0) < gate_risk:
        tripped = True
        reasons.append(f"risk<{gate_risk:.3f}")
    return tripped, reasons


def aggregate(
    blackboard: BlackboardView,
    params: AggregatorParams,
    math_load_bearing: bool = True,
) -> AggregationOutput:
    """Run the default aggregation pipeline (§5.2).

    Steps:
    1. Salience via reverse PageRank over the claim graph.
    2. Per-claim posterior via ESS or DS.
    3. Per-axis salience-weighted score (§5.1a).
    4. Tier-1 hard gates (§5.2 Tier 1).
    5. Weighted sum S (§5.2 Tier 2) and S_lambda (§5.1b).
    6. Assemble `AxisScore` list in canonical order.
    """
    # 1. Salience
    all_claim_ids: list[str] = []
    for cids in blackboard.claim_ids_by_axis.values():
        for cid in cids:
            if cid not in all_claim_ids:
                all_claim_ids.append(cid)
    salience = _salience_by_claim(all_claim_ids, blackboard.claim_graph_edges, params.salience)

    # 2. Per-claim posteriors
    claim_posteriors: dict[str, float] = {}
    claim_n_eff: dict[str, float] = {}
    for cid, evidence in blackboard.claim_evidence.items():
        res = _posterior_per_claim(evidence, params.prior_correct, params)
        claim_posteriors[cid] = res["posterior"]
        claim_n_eff[cid] = res["n_eff"]

    # 3. Per-axis salience-weighted score
    per_axis_score: dict[str, float] = {}
    per_axis_interval: dict[str, tuple[float, float] | None] = {}
    for axis, cids in blackboard.claim_ids_by_axis.items():
        s, _ = _axis_score_from_claims(cids, claim_posteriors, salience)
        per_axis_score[axis] = float(np.clip(s, 0.0, 1.0))
        # Interval from within-axis posterior distribution.
        posts = [claim_posteriors.get(c, 0.0) for c in cids]
        sals = [salience.get(c, 1.0) for c in cids]
        per_axis_interval[axis] = _axis_score_interval(posts, sals)

    # Fill any missing axes with 0 + wide interval.
    for axis in AXES_ORDER:
        if axis not in per_axis_score:
            per_axis_score[axis] = 0.0
            per_axis_interval[axis] = None

    # 4. Hard gates
    tripped, reasons = _check_hard_gates(per_axis_score, params.hard_gates, math_load_bearing)

    # 5. Weighted sum + S_lambda
    weights = np.array(
        [blackboard.axis_weights.get(a, 0.0) for a in AXES_ORDER], dtype=np.float64
    )
    scores = np.array([per_axis_score[a] for a in AXES_ORDER], dtype=np.float64)
    uncertainties = np.array(
        [blackboard.axis_uncertainties.get(a, 0.0) for a in AXES_ORDER], dtype=np.float64
    )
    # Normalize weights.
    wsum = weights.sum()
    weights_norm = weights / wsum if wsum > 0 else np.full_like(weights, 1.0 / weights.size)
    s_point = float(np.clip((weights_norm * scores).sum(), 0.0, 1.0))
    s_lambda_bundle = s_lambda_aggregate(scores, uncertainties, weights_norm)

    # 6. Assemble AxisScore list
    axes_out: list[AxisScore] = []
    for axis in AXES_ORDER:
        axes_out.append(
            AxisScore(
                axis=axis,
                score=per_axis_score[axis],
                uncertainty=float(
                    np.clip(blackboard.axis_uncertainties.get(axis, 0.0), 0.0, 1.0)
                ),
                reliability_prior=float(
                    np.clip(blackboard.axis_reliability_prior.get(axis, 0.5), 0.0, 1.0)
                ),
                interval=per_axis_interval[axis],
                components=[],
            )
        )

    metadata = {
        "aggregator_kind": params.kind,
        "n_claims": len(all_claim_ids),
        "mean_n_eff": (
            float(np.mean(list(claim_n_eff.values()))) if claim_n_eff else 0.0
        ),
        "hard_gate_tripped": tripped,
        "hard_gate_reasons": reasons,
        "salience_damping": params.salience.damping,
        "learned_thresholds_applied": sorted(params.hard_gates.keys()),
    }

    return AggregationOutput(
        axes=axes_out,
        s_point=s_point,
        s_lambda_bundle=s_lambda_bundle,
        hard_gate_tripped=tripped,
        hard_gate_reasons=reasons,
        aggregation_metadata=metadata,
    )


def log_lrs_from_verifier_results(results: list[VerifierResult]) -> np.ndarray:
    """Utility: extract np.ndarray of log_likelihood_ratio, status-gated.

    Unverifiable results contribute a zero-informative log-LR.
    """
    out = []
    for r in results:
        if r.status == VerifierStatus.UNVERIFIABLE:
            out.append(0.0)
        else:
            out.append(float(r.log_likelihood_ratio))
    return np.asarray(out, dtype=np.float64)
