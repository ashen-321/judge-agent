"""Aggregator package.

Top-level entry points:
- `aggregate(blackboard, policy)` — full per-axis aggregation producing
  `list[AxisScore]`.
- `ess_scaling.aggregate_logits(...)` — default ESS path.
- `dawid_skene.aggregate_logits(...)` — DS path, promoted when the DS transition gates pass.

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
