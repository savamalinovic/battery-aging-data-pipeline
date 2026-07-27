"""Training-only temporal consistency regularization for shared-risk survival.

The regularizer is deliberately separate from the shared-risk architecture:
it only adds a loss term while fitting a fold, and always uses the ordinary
weighted survival NLL for validation, early stopping, and selection.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from pipeline.ml.discrete_time_survival import discrete_time_survival_nll, model_parameter_count
from pipeline.ml.search_protocol_aware_neural_survival import (
    CORE_FEATURE_SET,
    FEATURE_SET_NAMES,
    ProtocolNeuralCandidate,
    ProtocolPreprocessor,
    _TransformedFeatureIdentity,
    _assert_targets_and_weights_unchanged,
    _selected_prediction_metadata,
    _write_selected_fold_artifacts,
    fit_protocol_preprocessor,
    validate_selected_oof_predictions,
)
from pipeline.ml.search_shared_risk_neural_survival import estimate_weighted_baseline_hazard_logits
from pipeline.ml.shared_risk_neural_survival import SharedRiskNeuralSurvivalMLP
from pipeline.ml.train_neural_survival import (
    EXPLORATORY_METRIC_SCOPE,
    FoldSplit,
    FoldTrainingResult,
    TrainingConfig,
    TRAINING_HISTORY_COLUMNS,
    _event_battery_count,
    _event_landmark_mae,
    _fold_tensors,
    _predict_test_rows,
    _rows_for_batteries,
    _weighted_loss,
    make_grouped_folds,
    seed_everything,
    train_one_fold,
    validate_training_dataset,
)


TEMPORAL_LAMBDAS = (("lambda_0", 0.0), ("lambda_001", 0.01), ("lambda_01", 0.1), ("lambda_1", 1.0))
SELECTION_TOLERANCE = 1e-8


@dataclass
class TemporalConsistencySearchResult:
    folds: list[FoldSplit]
    candidate_results: pd.DataFrame
    fold_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame
    reproduction: pd.DataFrame
    selected_metadata_paths: list[Path]


def temporal_pair_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Return eligible adjacent within-battery pairs, ordered by prediction cycle."""
    required = {"battery_id", "prediction_cycle", "relative_capacity"}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError("temporal penalty requires columns: " + ", ".join(missing))
    ordered = rows.reset_index(drop=True).copy()
    ordered["row_index"] = np.arange(len(ordered), dtype=np.int64)
    ordered["battery_id"] = ordered["battery_id"].astype(str)
    ordered = ordered.sort_values(["battery_id", "prediction_cycle"], kind="stable")
    records: list[dict[str, object]] = []
    for battery_id, group in ordered.groupby("battery_id", sort=False):
        values = group.reset_index(drop=True)
        for position in range(1, len(values)):
            earlier, later = values.iloc[position - 1], values.iloc[position]
            if float(later["relative_capacity"]) <= float(earlier["relative_capacity"]):
                records.append({
                    "battery_id": battery_id,
                    "earlier_position": int(earlier["row_index"]),
                    "later_position": int(later["row_index"]),
                    "earlier_prediction_cycle": int(earlier["prediction_cycle"]),
                    "later_prediction_cycle": int(later["prediction_cycle"]),
                })
    return pd.DataFrame(records, columns=("battery_id", "earlier_position", "later_position", "earlier_prediction_cycle", "later_prediction_cycle"))


def temporal_consistency_penalty(scalar_risk: torch.Tensor, rows: pd.DataFrame) -> torch.Tensor:
    """Mean battery-level ReLU-squared decrease penalty, or differentiable zero."""
    if scalar_risk.ndim != 1 or len(scalar_risk) != len(rows):
        raise ValueError("scalar_risk must be one value per supplied row")
    return _temporal_penalty_from_pairs(scalar_risk, temporal_pair_table(rows))


def _temporal_penalty_from_pairs(scalar_risk: torch.Tensor, pairs: pd.DataFrame) -> torch.Tensor:
    """Apply a precomputed pair table; used to keep full-batch training cheap."""
    if pairs.empty:
        return scalar_risk.sum() * 0.0
    battery_losses = []
    for _, group in pairs.groupby("battery_id", sort=False):
        earlier = torch.as_tensor(group["earlier_position"].to_numpy(copy=True), dtype=torch.long, device=scalar_risk.device)
        later = torch.as_tensor(group["later_position"].to_numpy(copy=True), dtype=torch.long, device=scalar_risk.device)
        battery_losses.append(torch.relu(scalar_risk[earlier] - scalar_risk[later]).square().mean())
    return torch.stack(battery_losses).mean()


def train_one_fold_temporal(
    train_rows: pd.DataFrame, validation_rows: pd.DataFrame, scaler: object, *, fold_number: int,
    config: TrainingConfig, feature_names: Sequence[str], model_factory, temporal_lambda: float,
) -> FoldTrainingResult:
    """Fit a fold; validation and best-state tracking intentionally exclude penalty."""
    if temporal_lambda < 0:
        raise ValueError("temporal_lambda cannot be negative")
    # This exact path is the lambda-zero reproduction contract.
    if temporal_lambda == 0.0:
        return train_one_fold(train_rows, validation_rows, scaler, fold_number=fold_number,
                              config=config, feature_names=feature_names, model_factory=model_factory)
    seed_everything(config.random_seed)
    train_tensors = _fold_tensors(train_rows, scaler, feature_names=feature_names)
    validation_tensors = _fold_tensors(validation_rows, scaler, feature_names=feature_names)
    training_pairs = temporal_pair_table(train_rows)
    model: nn.Module = model_factory()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_epoch, best_validation_loss, best_state = 0, float("inf"), None
    early_reference, without_improvement, history_rows = float("inf"), 0, []
    for epoch in range(1, config.maximum_epochs + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        survival_nll = _weighted_loss(model, train_tensors, config=config)
        scalar_risk = model.scalar_risk_score(train_tensors[0])
        penalty = _temporal_penalty_from_pairs(scalar_risk, training_pairs)
        training_loss = survival_nll + temporal_lambda * penalty
        training_loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = _weighted_loss(model, validation_tensors, config=config)
        value = float(validation_loss.cpu())
        history_rows.append({"fold_number": fold_number, "epoch": epoch,
            "training_loss": float(training_loss.detach().cpu()), "validation_loss": value,
            "is_best_epoch": False, "metric_scope": EXPLORATORY_METRIC_SCOPE})
        if value < best_validation_loss:
            best_epoch, best_validation_loss, best_state = epoch, value, copy.deepcopy(model.state_dict())
        if value < early_reference - config.minimum_improvement:
            early_reference, without_improvement = value, 0
        else:
            without_improvement += 1
            if without_improvement >= config.early_stopping_patience:
                break
    if best_state is None:
        raise RuntimeError("temporal training did not produce a finite best state")
    model.load_state_dict(best_state)
    history = pd.DataFrame(history_rows, columns=TRAINING_HISTORY_COLUMNS)
    history.loc[history["epoch"].eq(best_epoch), "is_best_epoch"] = True
    return FoldTrainingResult(model=model, history=history, best_epoch=best_epoch, best_validation_loss=best_validation_loss)


def select_temporal_lambda(candidate_results: pd.DataFrame, *, tolerance: float = SELECTION_TOLERANCE) -> float:
    """Select minimum validation NLL, breaking tolerance ties toward smaller lambda."""
    required = {"temporal_lambda", "best_validation_nll"}
    if missing := required.difference(candidate_results.columns):
        raise ValueError("temporal candidate results missing: " + ", ".join(sorted(missing)))
    losses = pd.to_numeric(candidate_results["best_validation_nll"], errors="coerce")
    if candidate_results.empty or not np.isfinite(losses).all():
        raise ValueError("best_validation_nll must be nonempty and finite")
    minimum = float(losses.min())
    return float(candidate_results.loc[losses <= minimum + tolerance].sort_values("temporal_lambda", kind="stable").iloc[0]["temporal_lambda"])


def _selected_policies(shared_candidates: pd.DataFrame, shared_metrics: pd.DataFrame, folds: list[FoldSplit]) -> dict[int, ProtocolNeuralCandidate]:
    selected = shared_candidates.loc[shared_candidates["selected_for_fold"].astype(bool)].copy()
    if selected.groupby("fold_number").size().ne(1).any() or set(selected["fold_number"]) != {fold.fold_number for fold in folds}:
        raise ValueError("shared-risk candidate artifact must contain exactly one selected policy per current fold")
    metric_ids = shared_metrics.set_index("fold_number")["selected_candidate_id"].astype(str).to_dict()
    policies = {}
    for row in selected.itertuples(index=False):
        if metric_ids.get(int(row.fold_number)) != str(row.candidate_id):
            raise ValueError(f"shared-risk artifacts disagree for fold {row.fold_number}")
        policies[int(row.fold_number)] = ProtocolNeuralCandidate(str(row.candidate_id), str(row.feature_set), tuple(int(value) for value in row.hidden_layers), float(row.dropout), float(row.learning_rate))
    return policies


def _reproduction_check(result: pd.DataFrame, shared_oof: pd.DataFrame, shared_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold_number, predicted in result.groupby("fold_number", sort=True):
        original = shared_oof.loc[shared_oof["fold_number"].eq(fold_number)].sort_values(["battery_id", "prediction_cycle"]).reset_index(drop=True)
        predicted = predicted.sort_values(["battery_id", "prediction_cycle"]).reset_index(drop=True)
        columns = [name for name in predicted if name.startswith("predicted_") and name in original]
        if len(original) != len(predicted) or not original[["battery_id", "prediction_cycle"]].equals(predicted[["battery_id", "prediction_cycle"]]):
            raise RuntimeError(f"lambda-zero reproduction keys differ for fold {fold_number}")
        prediction_difference = max(float(np.max(np.abs(predicted[name].to_numpy(float) - original[name].to_numpy(float)))) for name in columns)
        metrics = shared_metrics.loc[shared_metrics["fold_number"].eq(fold_number)].iloc[0]
        candidate = result.loc[result["fold_number"].eq(fold_number)].iloc[0]
        metric_difference = max(abs(float(candidate["weighted_test_nll"]) - float(metrics["weighted_test_nll"])), abs(float(candidate["event_landmark_mae_expected_rul"]) - float(metrics["event_landmark_mae_expected_rul"])), abs(float(candidate["event_landmark_mae_median_rul"]) - float(metrics["event_landmark_mae_median_rul"])))
        epoch_match = int(candidate["best_epoch"]) == int(metrics["best_epoch"])
        if prediction_difference > 1e-6 or metric_difference > 1e-6 or not epoch_match:
            raise RuntimeError(f"lambda-zero reproduction failed for fold {fold_number}: prediction={prediction_difference:.3g}, metric={metric_difference:.3g}, epoch_match={epoch_match}")
        rows.append({"fold_number": int(fold_number), "maximum_oof_prediction_difference": prediction_difference, "maximum_fold_metric_difference": metric_difference, "best_epoch_match": epoch_match})
    return pd.DataFrame(rows)


def run_temporal_consistency_search(
    dataset: pd.DataFrame, *, shared_candidate_results_path: Path, shared_fold_metrics_path: Path,
    shared_oof_predictions_path: Path, model_directory: Path, candidate_results_path: Path,
    fold_metrics_path: Path, oof_predictions_path: Path, config: TrainingConfig = TrainingConfig(),
) -> TemporalConsistencySearchResult:
    """Run the four fixed lambdas while reusing every shared-risk fold policy."""
    validate_training_dataset(dataset)
    if "relative_capacity" not in dataset:
        raise ValueError("survival landmark dataset must retain relative_capacity for temporal regularization")
    shared_candidates, shared_metrics, shared_oof = (pd.read_parquet(path) for path in (shared_candidate_results_path, shared_fold_metrics_path, shared_oof_predictions_path))
    folds = make_grouped_folds(dataset, number_of_folds=config.number_of_folds, validation_fraction=config.validation_fraction, random_seed=config.random_seed)
    policies = _selected_policies(shared_candidates, shared_metrics, folds)
    model_directory.mkdir(parents=True, exist_ok=True)
    for path in (candidate_results_path, fold_metrics_path, oof_predictions_path): path.parent.mkdir(parents=True, exist_ok=True)
    candidates, metrics, oof, metadata_paths, zero_metrics, zero_oof = [], [], [], [], [], []
    for fold in folds:
        policy = policies[fold.fold_number]
        train_rows, validation_rows = _rows_for_batteries(dataset, fold.train_battery_ids), _rows_for_batteries(dataset, fold.validation_battery_ids)
        preprocessor = fit_protocol_preprocessor(dataset, fold.train_battery_ids, feature_set=policy.feature_set)
        train_prepared, validation_prepared = preprocessor.prepare(train_rows), preprocessor.prepare(validation_rows)
        _assert_targets_and_weights_unchanged(train_rows, train_prepared); _assert_targets_and_weights_unchanged(validation_rows, validation_prepared)
        baseline = estimate_weighted_baseline_hazard_logits(train_rows, number_of_intervals=config.number_of_intervals, interval_width=config.interval_width)
        feature_names, input_dimension = list(preprocessor.transformed_feature_order), len(preprocessor.transformed_feature_order)
        parameter_count = model_parameter_count(SharedRiskNeuralSurvivalMLP(input_dimension, config.number_of_intervals, policy.hidden_layers, policy.dropout, baseline))
        trained: dict[float, FoldTrainingResult] = {}
        for lambda_id, temporal_lambda in TEMPORAL_LAMBDAS:
            candidate_config = replace(config, learning_rate=policy.learning_rate, random_seed=config.random_seed)
            training = train_one_fold_temporal(train_prepared, validation_prepared, _TransformedFeatureIdentity(), fold_number=fold.fold_number, config=candidate_config, feature_names=feature_names, model_factory=lambda: SharedRiskNeuralSurvivalMLP(input_dimension, config.number_of_intervals, policy.hidden_layers, policy.dropout, baseline), temporal_lambda=temporal_lambda)
            trained[temporal_lambda] = training
            candidates.append({"fold_number": fold.fold_number, "lambda_id": lambda_id, "temporal_lambda": temporal_lambda, "shared_risk_candidate_id": policy.candidate_id, "feature_set": policy.feature_set, "hidden_layers": list(policy.hidden_layers), "dropout": policy.dropout, "learning_rate": policy.learning_rate, "random_seed": config.random_seed, "best_epoch": training.best_epoch, "best_validation_nll": training.best_validation_loss, "selected_for_fold": False})
        current = pd.DataFrame([row for row in candidates if row["fold_number"] == fold.fold_number])
        selected_lambda = select_temporal_lambda(current)
        for row in candidates:
            if row["fold_number"] == fold.fold_number: row["selected_for_fold"] = row["temporal_lambda"] == selected_lambda
        test_rows = _rows_for_batteries(dataset, fold.test_battery_ids)
        test_prepared = preprocessor.prepare(test_rows); _assert_targets_and_weights_unchanged(test_rows, test_prepared)
        selected_training = trained[selected_lambda]
        selected_config = replace(config, learning_rate=policy.learning_rate, random_seed=config.random_seed)
        predictions, test_nll = _predict_test_rows(selected_training.model, test_prepared, _TransformedFeatureIdentity(), fold_number=fold.fold_number, config=selected_config, feature_names=feature_names)
        predictions = _selected_prediction_metadata(predictions, policy, parameter_count, input_dimension)
        with torch.no_grad():
            features = torch.as_tensor(test_prepared.loc[:, feature_names].to_numpy(np.float32), dtype=torch.float32)
            predictions["predicted_scalar_risk_score"] = selected_training.model.scalar_risk_score(features).numpy()
        predictions["selected_temporal_lambda"] = selected_lambda
        oof.append(predictions)
        selected_row = next(row for row in candidates if row["fold_number"] == fold.fold_number and row["temporal_lambda"] == selected_lambda)
        metrics.append({"fold_number": fold.fold_number, "metric_scope": EXPLORATORY_METRIC_SCOPE, "selected_lambda_id": selected_row["lambda_id"], "selected_temporal_lambda": selected_lambda, "selected_candidate_id": policy.candidate_id, "selected_feature_set": policy.feature_set, "weighted_test_nll": test_nll, "event_landmark_mae_expected_rul": _event_landmark_mae(predictions, test_rows, "predicted_restricted_expected_rul"), "event_landmark_mae_median_rul": _event_landmark_mae(predictions, test_rows, "predicted_median_rul"), "best_epoch": selected_training.best_epoch, "best_validation_nll": selected_training.best_validation_loss, "train_battery_count": len(fold.train_battery_ids), "validation_battery_count": len(fold.validation_battery_ids), "test_battery_count": len(fold.test_battery_ids), "train_event_battery_count": _event_battery_count(dataset, fold.train_battery_ids), "validation_event_battery_count": _event_battery_count(dataset, fold.validation_battery_ids), "test_event_battery_count": _event_battery_count(dataset, fold.test_battery_ids)})
        # Save only the validation-selected model after the outer-test evaluation.
        paths = _write_selected_fold_artifacts(output_directory=model_directory, fold=fold, candidate=policy, parameter_count=parameter_count, transformed_input_dimension=input_dimension, candidate_seed=config.random_seed, training=selected_training, preprocessor=preprocessor, config=config, feature_names=feature_names)
        metadata_path = paths[2]; metadata = json.loads(metadata_path.read_text())
        metadata.update({"temporal_regularization": {"selected_lambda": selected_lambda, "selection_metric": "unregularized_validation_survival_nll", "training_pairs": "training_batteries_only", "tie_break": "smaller_lambda_within_1e-8"}, "baseline_hazard_initialization": {"method": "weighted_training_only_nonparametric_interval_hazards", "initial_baseline_hazard_logits": baseline.astype(float).tolist(), "validation_test_values_used": False}})
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        metadata_paths.append(metadata_path)
        zero = trained[0.0]; zero_predictions, zero_nll = _predict_test_rows(zero.model, test_prepared, _TransformedFeatureIdentity(), fold_number=fold.fold_number, config=selected_config, feature_names=feature_names)
        with torch.no_grad(): zero_predictions["predicted_scalar_risk_score"] = zero.model.scalar_risk_score(features).numpy()
        zero_oof.append(zero_predictions)
        zero_metrics.append({"fold_number": fold.fold_number, "weighted_test_nll": zero_nll, "event_landmark_mae_expected_rul": _event_landmark_mae(zero_predictions, test_rows, "predicted_restricted_expected_rul"), "event_landmark_mae_median_rul": _event_landmark_mae(zero_predictions, test_rows, "predicted_median_rul"), "best_epoch": zero.best_epoch})
    candidate_results, fold_metrics = pd.DataFrame(candidates), pd.DataFrame(metrics)
    oof_predictions = pd.concat(oof, ignore_index=True).sort_values(["battery_id", "prediction_cycle"]).reset_index(drop=True)
    validate_selected_oof_predictions(dataset, oof_predictions)
    zero_prediction_frame = pd.concat(zero_oof, ignore_index=True)
    zero_metric_frame = pd.DataFrame(zero_metrics)
    zero_prediction_frame = zero_prediction_frame.merge(zero_metric_frame, on="fold_number", validate="many_to_one")
    reproduction = _reproduction_check(zero_prediction_frame, shared_oof, shared_metrics)
    candidate_results.to_parquet(candidate_results_path, index=False); fold_metrics.to_parquet(fold_metrics_path, index=False); oof_predictions.to_parquet(oof_predictions_path, index=False)
    return TemporalConsistencySearchResult(folds, candidate_results, fold_metrics, oof_predictions, reproduction, metadata_paths)
