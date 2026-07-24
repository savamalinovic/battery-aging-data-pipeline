"""Machine-learning utilities for the NASA battery pipeline."""

from pipeline.ml.build_survival_dataset import (
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    PROTOCOL_COLUMNS,
    build_survival_dataset,
    build_survival_dataset_summary,
    validate_survival_dataset,
)
from pipeline.ml.discrete_time_survival import (
    DiscreteTimeSurvivalMLP,
    discrete_time_survival_nll,
    duration_to_interval_index,
    event_probability_by_horizon,
    expected_rul_from_survival,
    hazards_to_survival,
    logits_to_hazards,
    logits_to_survival,
    median_rul_from_survival,
    model_parameter_count,
    restricted_expected_rul_from_survival,
)

__all__ = [
    "FEATURE_COLUMNS",
    "FORBIDDEN_FEATURE_COLUMNS",
    "PROTOCOL_COLUMNS",
    "build_survival_dataset",
    "build_survival_dataset_summary",
    "validate_survival_dataset",
    "DiscreteTimeSurvivalMLP",
    "discrete_time_survival_nll",
    "duration_to_interval_index",
    "event_probability_by_horizon",
    "expected_rul_from_survival",
    "hazards_to_survival",
    "logits_to_hazards",
    "logits_to_survival",
    "median_rul_from_survival",
    "model_parameter_count",
    "restricted_expected_rul_from_survival",
]
