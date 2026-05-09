"""Aggregator package (design §2.4, §5.1, §5.2).

Top-level entry points:
- `aggregate(blackboard, policy)` — full per-axis aggregation producing
  `list[AxisScore]`.
- `ess_scaling.aggregate_logits(...)` — default ESS path (§2.4).
- `dawid_skene.aggregate_logits(...)` — DS path, promoted per §B.7.

Every numeric threshold in this package is a seed that is overridden by
values loaded from a `CalibrationArtifact` at runtime. Raw numbers in the
code are not production-valid on their own.
"""

from judge.aggregator.aggregate import AggregatorParams, aggregate
from judge.aggregator.ess_scaling import AggregationResult, EssParams
from judge.aggregator.ess_scaling import aggregate_logits as ess_aggregate_logits
from judge.aggregator.dawid_skene import DawidSkeneModel, DsParams
from judge.aggregator.dawid_skene import aggregate_logits as ds_aggregate_logits
from judge.aggregator.s_lambda import s_lambda_aggregate
from judge.aggregator.salience import salience_reverse_pagerank

__all__ = [
    "AggregatorParams",
    "AggregationResult",
    "DawidSkeneModel",
    "DsParams",
    "EssParams",
    "aggregate",
    "ds_aggregate_logits",
    "ess_aggregate_logits",
    "s_lambda_aggregate",
    "salience_reverse_pagerank",
]
