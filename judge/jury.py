"""Dynamic jury construction (v5 §DYNAMIC JURY CONSTRUCTION).

`build_jury(case, policy)` is a PURE function — given the same inputs it
produces the same Jury, unit-testable with a deterministic `random.Random(seed)`
for the temperature schedule.

Rules (from v5 §DYNAMIC JURY CONSTRUCTION):
    * Low complexity + low safety              → n=1, single_pass,     thr=0.5
    * Medium complexity                        → n=3, one_round_debate, thr=0.67
    * High complexity OR high safety           → n=5, DDCR(2),          thr=0.8
    * Safety-critical OR adversarial-flagged   → n=7, DDCR(3),          thr=0.85
    * Math-proof profile                       → n=3 LLM + SMT+CAS;
                                                 threshold on LLM jurors only
    * Cap by budget: never exceed max_jurors; downshift intensity first.
    * Homogeneity: any model family > 50% of jurors raises HomogeneousJuryError.

Model diversity uses `config/providers.yaml`: each provider declares a
`family` tag; we enumerate the registry, pick the most diverse subset
honoring the desired `n_jurors`, and only fall back to a narrower pool when
the config is understocked.

The persisted `construction_rationale` + `model_family_counts` are written
onto `Jury` so operators can audit why a case got this panel (§TRANSPARENCY).
"""
from __future__ import annotations

import itertools
import logging
import math
import random
from pathlib import Path
from typing import Any

import yaml

from schemas.jury import CaseDescriptor, ConstructionRationale, Jury

log = logging.getLogger(__name__)


class HomogeneousJuryError(ValueError):
    """Build failure: the constructed panel has > 50% of one family."""


_DEFAULT_REGISTRY_PATH = Path(__file__).parent.parent / "config" / "providers.yaml"


# Complexity thresholds — seeds; real values can come from policy overrides.
_MED_COMPLEXITY = 0.33
_HIGH_COMPLEXITY = 0.66
_HIGH_SAFETY = 0.66
_SAFETY_CRITICAL = 0.85


def load_provider_registry(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load providers.yaml. Lightweight function used by jury.py and tests."""
    p = Path(path) if path else _DEFAULT_REGISTRY_PATH
    with p.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    registry = doc.get("registry", [])
    if not registry:
        raise RuntimeError(f"provider_registry_empty:{p}")
    return registry


def _pick_diverse_models(
    registry: list[dict[str, Any]],
    n: int,
    *,
    prefer: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Deterministic selection of `n` models maximizing family diversity.

    Strategy: group registry entries by family, sort each group by
    capability_rank (best first), then round-robin pick the top-ranked
    model per family until `n` is filled. `prefer` lists family names to
    pull first (used by debate adversary pairings).

    This ensures the jury always gets the highest-capability model from
    each vendor, maximizing both diversity and quality.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in registry:
        groups.setdefault(entry.get("family", "unknown"), []).append(entry)

    # Sort each family bucket by capability_rank (lower = better).
    for family in groups:
        groups[family].sort(key=lambda e: e.get("capability_rank", 99))

    family_order = list(prefer) + [f for f in groups if f not in prefer]

    picked: list[dict[str, Any]] = []
    round_idx = 0
    while len(picked) < n:
        progressed = False
        for family in family_order:
            bucket = groups.get(family, [])
            if round_idx < len(bucket):
                picked.append(bucket[round_idx])
                progressed = True
                if len(picked) == n:
                    break
        if not progressed:
            break
        round_idx += 1
    return picked


def _family_counts(models: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m in models:
        fam = m.get("family", "unknown")
        counts[fam] = counts.get(fam, 0) + 1
    return counts


def _temperature_schedule(n: int, seed: int) -> list[float]:
    """Deterministic, diverse temperature assignment across jurors.

    Low-temperature anchor juror at index 0, then a spread in [0.2, 1.0].
    The spread is seeded by `seed` so tests can pin the exact sequence.
    """
    rng = random.Random(seed)
    if n == 1:
        return [0.0]
    anchors = [0.0]
    remaining = n - 1
    step = 0.8 / max(remaining, 1)
    samples = [round(0.2 + step * i, 3) for i in range(remaining)]
    rng.shuffle(samples)
    return anchors + samples


def _diversity_score(family_counts: dict[str, int], n: int) -> float:
    """Simpson diversity index complement: 1 - sum(p_i^2). 1.0 = perfectly diverse."""
    if n <= 0:
        return 0.0
    return round(1.0 - sum((c / n) ** 2 for c in family_counts.values()), 4)


def _rule_for_case(case: CaseDescriptor, policy_max_jurors: int) -> tuple[str, int, str, float]:
    """Return (rule_name, n_jurors, intensity, consensus_threshold) before downshift."""
    is_math_proof = case.artifact_type.lower() in ("math_proof", "math-proof", "proof")
    if is_math_proof:
        return "math_proof", 3, "one_round_debate", 0.67
    if case.safety_criticality >= _SAFETY_CRITICAL or case.adversarial_flag:
        return "safety_critical_or_adversarial", 7, "N_round_DDCR(3)", 0.85
    if case.estimated_complexity >= _HIGH_COMPLEXITY or case.safety_criticality >= _HIGH_SAFETY:
        return "high_complexity_or_high_safety", 5, "N_round_DDCR(2)", 0.80
    if case.estimated_complexity >= _MED_COMPLEXITY:
        return "medium_complexity", 3, "one_round_debate", 0.67
    return "low_complexity_low_safety", 1, "single_pass", 0.50


def _downshift(
    *,
    n: int,
    intensity: str,
    budget_tier: str,
    policy_max_jurors: int,
) -> tuple[int, str, list[str]]:
    """Apply budget-driven downshifts: intensity first, then jurors.

    Quick-screen caps to n=1, single_pass; standard caps to n=3, one_round_debate;
    deep preserves the rule output modulo max_jurors.
    """
    downshifts: list[str] = []
    budget_caps = {
        "quick-screen": (1, "single_pass"),
        "standard": (3, "one_round_debate"),
        "deep": (policy_max_jurors, intensity),
    }
    cap_n, cap_intensity = budget_caps.get(budget_tier, (policy_max_jurors, intensity))
    if n > cap_n:
        downshifts.append(f"juror_cap:{n}->{cap_n}({budget_tier})")
        n = cap_n
    # Intensity cannot exceed the cap for this budget tier (single_pass < one_round_debate < DDCR).
    order = ["single_pass", "one_round_debate", "N_round_DDCR(2)", "N_round_DDCR(3)"]
    if order.index(intensity) > order.index(cap_intensity):
        downshifts.append(f"intensity_cap:{intensity}->{cap_intensity}({budget_tier})")
        intensity = cap_intensity
    if n > policy_max_jurors:
        downshifts.append(f"max_jurors:{n}->{policy_max_jurors}")
        n = policy_max_jurors
    if n % 2 == 0:
        n = n - 1  # jurors must be odd
        downshifts.append(f"parity_cap:{n + 1}->{n}")
    return max(n, 1), intensity, downshifts


def _check_homogeneity(family_counts: dict[str, int], n: int) -> None:
    if n == 1:
        return  # single-juror panels are homogeneous by definition; skip.
    for fam, c in family_counts.items():
        if c > n / 2:  # > 50%
            raise HomogeneousJuryError(
                f"homogeneous_jury:{fam}={c}/{n}>50% — diversify providers.yaml"
            )


def build_jury(
    case: CaseDescriptor,
    policy: Any,
    *,
    registry: list[dict[str, Any]] | None = None,
    seed: int = 0,
) -> Jury:
    """Pure jury constructor.

    Args:
        case: CaseDescriptor (from ingestor).
        policy: object exposing `.max_jurors: int`.
        registry: optional override of the provider registry (default = load
            `config/providers.yaml`). Tests inject a stub registry here.
        seed: deterministic seed for the temperature schedule.
    """
    reg = registry if registry is not None else load_provider_registry()
    max_jurors = int(getattr(policy, "max_jurors", 11))

    rule, n, intensity, threshold = _rule_for_case(case, max_jurors)

    n, intensity, downshifts = _downshift(
        n=n,
        intensity=intensity,
        budget_tier=case.budget_tier,
        policy_max_jurors=max_jurors,
    )

    # For math_proof profile, we keep n=3 LLM + SMT+CAS verifiers. The Jury
    # record covers only the LLM portion here; the SMT+CAS panel runs in the
    # verifier panel regardless of jury.
    picked = _pick_diverse_models(reg, n)
    if len(picked) < n:
        downshifts.append(f"registry_short:{len(picked)}<{n}")
        n = len(picked) or 1
        picked = picked[:n]

    family_counts = _family_counts(picked)
    _check_homogeneity(family_counts, n)

    temps = _temperature_schedule(n, seed)
    diversity = _diversity_score(family_counts, n)

    rationale = ConstructionRationale(
        case_descriptor=case,
        triggering_rule=rule,
        downshifts_applied=downshifts,
    )

    diversity_constraint = {
        "min_families": max(1, math.ceil(n / 2)),
        "target_families": len(family_counts),
    }

    return Jury(
        n_jurors=n,
        intensity=intensity,  # type: ignore[arg-type]
        consensus_threshold=threshold,
        model_diversity_constraint=diversity_constraint,
        diversity_score=diversity,
        temperature_schedule=temps,
        model_ids=[m["id"] for m in picked],
        model_family_counts=family_counts,
        construction_rationale=rationale,
    )
