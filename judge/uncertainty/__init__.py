"""Uncertainty decomposition (design §6.4, Appendix C).

Four signals, not two:
  1. Ensemble aleatoric (approx) -- BALD identity
  2. Ensemble epistemic   (approx) -- BALD identity (mutual information)
  3. Semantic entropy (Farquhar 2024, bidirectional-entailment clustering)
  4. Perturbation stability (paraphrase / reorder / field-rename invariance)

The ensemble-BALD split is APPROXIMATE under heterogeneous LLM ensembles;
triangulate with semantic entropy and perturbation stability before
acting on it. See bald.py docstring for the full caveat.
"""
from judge.uncertainty.bald import BALDResult, bald
from judge.uncertainty.perturbation import (
    PerturbationResult,
    stability,
)
from judge.uncertainty.semantic_entropy import (
    NLIClient,
    Sample,
    SemEntParams,
    SemEntResult,
    semantic_entropy,
)

__all__ = [
    "BALDResult",
    "NLIClient",
    "PerturbationResult",
    "Sample",
    "SemEntParams",
    "SemEntResult",
    "bald",
    "semantic_entropy",
    "stability",
]
