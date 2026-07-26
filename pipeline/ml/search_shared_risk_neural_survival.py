"""Leakage-safe structured shared-risk search using explicit protocol hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from pipeline.ml.discrete_time_survival import duration_to_interval_index
from pipeline.ml.search_protocol_aware_neural_survival import (
    CORE_FEATURE_SET,
    CORE_PLUS_PROTOCOL_FEATURE_SET,
    ProtocolNeuralCandidate,
    ProtocolNeuralSearchResult,
    ProtocolPreprocessor,
    ProtocolSearchHooks,
    fit_protocol_preprocessor,
    run_protocol_aware_search,
    select_candidate_id,
    validate_selected_oof_predictions,
)
from pipeline.ml.shared_risk_neural_survival import SharedRiskNeuralSurvivalMLP
from pipeline.ml.train_neural_survival import TrainingConfig


SharedRiskCandidate = ProtocolNeuralCandidate
SHARED_RISK_CANDIDATES = (
    SharedRiskCandidate("shared_core_hidden8", CORE_FEATURE_SET, (8,), 0.2, 0.001),
    SharedRiskCandidate("shared_core_hidden16_8", CORE_FEATURE_SET, (16, 8), 0.2, 0.001),
    SharedRiskCandidate("shared_protocol_hidden8", CORE_PLUS_PROTOCOL_FEATURE_SET, (8,), 0.2, 0.001),
    SharedRiskCandidate("shared_protocol_hidden16_8", CORE_PLUS_PROTOCOL_FEATURE_SET, (16, 8), 0.2, 0.001),
)
CANDIDATES = SHARED_RISK_CANDIDATES
SharedRiskSearchResult = ProtocolNeuralSearchResult


def estimate_weighted_baseline_hazard_logits(
    train_rows: pd.DataFrame, *, number_of_intervals: int = 20, interval_width: int = 10
) -> np.ndarray:
    """Estimate clipped weighted hazards from the supplied training rows only."""
    if train_rows.empty:
        raise ValueError("cannot initialize baseline from empty training rows")
    durations = torch.as_tensor(train_rows["remaining_observed_duration"].to_numpy(np.int64, copy=True))
    indices = duration_to_interval_index(
        durations, interval_width=interval_width,
        maximum_horizon=number_of_intervals * interval_width,
        number_of_intervals=number_of_intervals,
    ).numpy()
    events = train_rows["event_observed"].astype(bool).to_numpy()
    weights = train_rows["sample_weight"].to_numpy(dtype=float)
    hazards = [
        float(np.clip(
            weights[(indices == interval) & events].sum() / weights[indices >= interval].sum()
            if weights[indices >= interval].sum() > 0 else 0.0,
            1e-5, 1.0 - 1e-5,
        ))
        for interval in range(number_of_intervals)
    ]
    values = np.asarray(hazards, dtype=np.float32)
    return np.log(values / (1.0 - values))


def candidate_parameter_count(candidate: SharedRiskCandidate, *, transformed_input_dimension: int,
                              number_of_intervals: int = 20) -> int:
    model = SharedRiskNeuralSurvivalMLP(transformed_input_dimension, number_of_intervals,
                                        candidate.hidden_layers, candidate.dropout)
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def run_shared_risk_search(
    dataset: pd.DataFrame, *, model_directory: Path, candidate_results_path: Path,
    fold_metrics_path: Path, oof_predictions_path: Path,
    config: TrainingConfig = TrainingConfig(),
    candidates: Sequence[SharedRiskCandidate] = SHARED_RISK_CANDIDATES,
) -> SharedRiskSearchResult:
    """Run fixed candidates with an explicit current-fold baseline argument."""

    def initialize_fold(fold, train_rows: pd.DataFrame, current_config: TrainingConfig) -> np.ndarray:
        del fold
        return estimate_weighted_baseline_hazard_logits(
            train_rows,
            number_of_intervals=current_config.number_of_intervals,
            interval_width=current_config.interval_width,
        )

    def model_factory(candidate, number_of_features: int, number_of_intervals: int,
                      baseline_logits: object) -> SharedRiskNeuralSurvivalMLP:
        return SharedRiskNeuralSurvivalMLP(number_of_features, number_of_intervals,
            candidate.hidden_layers, candidate.dropout, baseline_logits)

    def enrich_predictions(predictions: pd.DataFrame, model, test_rows: pd.DataFrame,
                           feature_names: Sequence[str]) -> pd.DataFrame:
        result = predictions.copy()
        features = torch.as_tensor(
            test_rows.loc[:, feature_names].to_numpy(dtype=np.float32), dtype=torch.float32
        )
        with torch.no_grad():
            result["predicted_scalar_risk_score"] = model.scalar_risk_score(features).cpu().numpy()
        return result

    def enrich_metadata(metadata, model, fold, baseline_logits: object) -> dict[str, object]:
        del metadata, model, fold
        return {
            "architecture": "baseline_hazard_logit[j] + scalar_risk_score",
            "risk_head_has_bias": False,
            "baseline_hazard_initialization": {
                "method": "weighted_training_only_nonparametric_interval_hazards",
                "initial_baseline_hazard_logits": np.asarray(baseline_logits, dtype=float).tolist(),
                "validation_test_values_used": False,
            },
        }

    torch.set_num_threads(1)
    return run_protocol_aware_search(
        dataset, model_directory=model_directory, candidate_results_path=candidate_results_path,
        fold_metrics_path=fold_metrics_path, oof_predictions_path=oof_predictions_path,
        config=config, candidates=candidates,
        hooks=ProtocolSearchHooks(
            model_factory=model_factory,
            fold_local_model_initialization=initialize_fold,
            prediction_enrichment=enrich_predictions,
            metadata_enrichment=enrich_metadata,
        ),
    )


run_search = run_shared_risk_search
