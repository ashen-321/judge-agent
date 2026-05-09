"""Perturbation stability probe (design §6.4 signal 4, §6.8).

Exercises the judge with paraphrase / reorder / field-rename perturbations
of the same input and measures verdict invariance. Low stability enters
the ordinal head's feature vector as an epistemic penalty.

This module is decoupled from the paraphrase/reorder *generators* (those
live alongside the ingest pipeline) — it consumes already-produced
perturbed verdicts and computes the invariance rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class PerturbationResult:
    """Summary of perturbation-stability probing.

    Attributes
    ----------
    stability:
        Fraction of perturbed verdicts whose label equals the baseline.
        In [0, 1]; 1.0 == perfect invariance.
    n_perturbations:
        Number of perturbed runs considered.
    baseline_label:
        The unperturbed label.
    agreeing_labels:
        Per-perturbation match (True/False), aligned to the input order.
    epistemic_penalty:
        ``1 - stability``; handy for downstream feature vectors.
    """

    stability: float
    n_perturbations: int
    baseline_label: str
    agreeing_labels: list[bool]
    epistemic_penalty: float


def stability(
    baseline_label: str,
    perturbed_labels: Sequence[str] | Iterable[str],
) -> PerturbationResult:
    """Compute verdict-invariance rate across perturbed runs.

    Parameters
    ----------
    baseline_label:
        Label from the unperturbed run.
    perturbed_labels:
        Labels from N perturbed runs.

    Returns
    -------
    PerturbationResult
        When ``n_perturbations == 0`` stability is 1.0 (vacuously stable,
        no signal); callers should flag this case as degraded.
    """
    labels = list(perturbed_labels)
    n = len(labels)
    if n == 0:
        return PerturbationResult(
            stability=1.0,
            n_perturbations=0,
            baseline_label=baseline_label,
            agreeing_labels=[],
            epistemic_penalty=0.0,
        )

    agrees = [lbl == baseline_label for lbl in labels]
    rate = sum(agrees) / n
    return PerturbationResult(
        stability=rate,
        n_perturbations=n,
        baseline_label=baseline_label,
        agreeing_labels=agrees,
        epistemic_penalty=1.0 - rate,
    )
