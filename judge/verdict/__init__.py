"""Verdict package (design Appendix A, §5.2, §6.3; deploy §VERDICT OUTPUT, §TRANSPARENCY).

Public surface:
- `ordinal_head.OrdinalHead` — proportional-odds cumulative-link model
  with L2 MLE + temperature scaling.
- `conformal.SplitConformalRegressor` — marginal-coverage interval on S.
- `conformal.APSConformalizer` — adaptive prediction sets on label.
- `conformal.AdaptiveConformalInference` — ACI shadow (Gibbs-Candes 2021).
- `abstention.AbstentionEvaluator` — closed-enum taxonomy + Jinja2 renderer.
- `disclosure.DisclosureRedactor` — per-tier masking + tenant override.
"""

from judge.verdict.abstention import (
    AbstentionEvaluator,
    AbstentionSignals,
    AbstentionThresholds,
)
from judge.verdict.conformal import (
    AdaptiveConformalInference,
    APSConformalizer,
    ConformalInterval,
    PredictionSet,
    SplitConformalRegressor,
)
from judge.verdict.disclosure import DisclosureRedactor
from judge.verdict.ordinal_head import AXES_ORDER, OrdinalHead, featurize

__all__ = [
    "AXES_ORDER",
    "AbstentionEvaluator",
    "AbstentionSignals",
    "AbstentionThresholds",
    "APSConformalizer",
    "AdaptiveConformalInference",
    "ConformalInterval",
    "DisclosureRedactor",
    "OrdinalHead",
    "PredictionSet",
    "SplitConformalRegressor",
    "featurize",
]
