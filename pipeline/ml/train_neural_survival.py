"""Grouped cross-validation training for the exploratory neural survival model."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS
from pipeline.ml.discrete_time_survival import (
    INTERVAL_WIDTH,
    MAXIMUM_HORIZON,
    NUMBER_OF_INTERVALS,
    DiscreteTimeSurvivalMLP,
    discrete_time_survival_nll,
    event_probability_by_horizon,
    expected_rul_from_survival,
    logits_to_survival,
    median_rul_from_survival,
)


LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001
MAXIMUM_EPOCHS = 500
EARLY_STOPPING_PATIENCE = 50
MINIMUM_IMPROVEMENT = 0.0001
RANDOM_SEED = 42
NUMBER_OF_FOLDS = 5
VALIDATION_FRACTION = 0.20
PREDICTION_HORIZONS = (10, 20, 50, 100, 200)
EXPLORATORY_METRIC_SCOPE = "exploratory"

OOF_PREDICTION_COLUMNS = (
    "battery_id",
    "prediction_cycle",
    "fold_number",
    "event_observed",
    "remaining_observed_duration",
    "predicted_median_rul",
    "predicted_restricted_expected_rul",
    "event_probability_10",
    "event_probability_20",
    "event_probability_50",
    "event_probability_100",
    "event_probability_200",
)

FOLD_METRIC_COLUMNS = (
    "fold_number",
    "metric_scope",
    "weighted_test_nll",
    "event_landmark_mae_expected_rul",
    "event_landmark_mae_median_rul",
    "best_epoch",
    "best_validation_loss",
    "train_battery_count",
    "validation_battery_count",
    "test_battery_count",
    "train_event_battery_count",
    "validation_event_battery_count",
    "test_event_battery_count",
)

TRAINING_HISTORY_COLUMNS = (
    "fold_number",
    "epoch",
    "training_loss",
    "validation_loss",
    "is_best_epoch",
    "metric_scope",
)

REQUIRED_DATA_COLUMNS = {
    "battery_id",
    "event_observed",
    "prediction_cycle",
    "remaining_observed_duration",
    "sample_weight",
    *FEATURE_COLUMNS,
}


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for reproducible grouped cross-validation training."""

    number_of_folds: int = NUMBER_OF_FOLDS
    validation_fraction: float = VALIDATION_FRACTION
    learning_rate: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    maximum_epochs: int = MAXIMUM_EPOCHS
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE
    minimum_improvement: float = MINIMUM_IMPROVEMENT
    random_seed: int = RANDOM_SEED
    interval_width: int = INTERVAL_WIDTH
    maximum_horizon: int = MAXIMUM_HORIZON
    number_of_intervals: int = NUMBER_OF_INTERVALS


@dataclass(frozen=True)
class FoldSplit:
    """Battery IDs assigned to the three disjoint portions of one fold."""

    fold_number: int
    train_battery_ids: tuple[str, ...]
    validation_battery_ids: tuple[str, ...]
    test_battery_ids: tuple[str, ...]


@dataclass
class FoldTrainingResult:
    """In-memory result from fitting one fold."""

    model: nn.Module
    history: pd.DataFrame
    best_epoch: int
    best_validation_loss: float


@dataclass
class CrossValidationResult:
    """Data frames and paths produced by grouped cross-validation."""

    folds: list[FoldSplit]
    oof_predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    training_history: pd.DataFrame
    checkpoint_paths: list[Path]
    scaler_paths: list[Path]


def seed_everything(random_seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and PyTorch and request deterministic CPU behavior."""
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def validate_training_dataset(dataset: pd.DataFrame) -> None:
    """Validate the model inputs and the equal-battery weighting invariant."""
    missing = sorted(REQUIRED_DATA_COLUMNS.difference(dataset.columns))
    if missing:
        raise ValueError(
            "survival landmark dataset is missing required columns: "
            + ", ".join(missing)
        )
    if dataset.empty:
        raise ValueError("survival landmark dataset is empty")

    event_counts = dataset.groupby("battery_id")["event_observed"].nunique()
    if (event_counts != 1).any():
        raise ValueError("event_observed must be constant within each battery")

    feature_values = dataset.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(feature_values).all():
        raise ValueError("model features contain NaN or infinite values")

    durations = dataset["remaining_observed_duration"].to_numpy(dtype=float)
    if (
        not np.isfinite(durations).all()
        or not np.equal(durations, np.floor(durations)).all()
        or (durations <= 0).any()
        or (durations > MAXIMUM_HORIZON).any()
    ):
        raise ValueError(
            "remaining_observed_duration must contain whole cycles from "
            f"1 through {MAXIMUM_HORIZON}"
        )

    weights = pd.to_numeric(dataset["sample_weight"], errors="coerce")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_weight must contain finite nonnegative values")
    weight_sums = (
        dataset.assign(_sample_weight=weights)
        .groupby("battery_id")["_sample_weight"]
        .sum()
        .to_numpy(dtype=float)
    )
    if not np.allclose(weight_sums, 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError(
            "sample_weight must sum to approximately one per battery"
        )


def build_battery_table(dataset: pd.DataFrame) -> pd.DataFrame:
    """Return one deterministic row per battery with its event indicator."""
    validate_training_dataset(dataset)
    battery_table = (
        dataset.assign(battery_id=dataset["battery_id"].astype(str))
        .groupby("battery_id", as_index=False, sort=True)
        .agg(event_observed=("event_observed", "first"))
    )
    battery_table["event_observed"] = battery_table[
        "event_observed"
    ].astype(bool)
    return battery_table


def _make_validation_split(
    outer_training: pd.DataFrame,
    *,
    fold_number: int,
    validation_fraction: float,
    random_seed: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=random_seed + fold_number,
    )
    try:
        train_indices, validation_indices = next(
            splitter.split(
                outer_training["battery_id"],
                outer_training["event_observed"].astype(int),
            )
        )
    except ValueError as exc:
        raise ValueError(
            "outer training fold is too small for a stratified validation "
            "split"
        ) from exc
    train_ids = tuple(
        sorted(
            outer_training.iloc[train_indices]["battery_id"].astype(str)
        )
    )
    validation_ids = tuple(
        sorted(
            outer_training.iloc[validation_indices]["battery_id"].astype(str)
        )
    )
    return train_ids, validation_ids


def make_grouped_folds(
    dataset: pd.DataFrame,
    *,
    number_of_folds: int = NUMBER_OF_FOLDS,
    validation_fraction: float = VALIDATION_FRACTION,
    random_seed: int = RANDOM_SEED,
) -> list[FoldSplit]:
    """Create deterministic event-stratified train/validation/test batteries."""
    if number_of_folds < 2:
        raise ValueError("number_of_folds must be at least two")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")

    batteries = build_battery_table(dataset)
    if len(batteries) < number_of_folds:
        raise ValueError("number_of_folds exceeds the number of batteries")

    splitter = StratifiedKFold(
        n_splits=number_of_folds,
        shuffle=True,
        random_state=random_seed,
    )
    folds: list[FoldSplit] = []
    try:
        split_iterator = splitter.split(
            batteries["battery_id"],
            batteries["event_observed"].astype(int),
        )
        for fold_number, (outer_train_indices, test_indices) in enumerate(
            split_iterator, start=1
        ):
            outer_training = batteries.iloc[
                outer_train_indices
            ].reset_index(drop=True)
            test_ids = tuple(
                sorted(batteries.iloc[test_indices]["battery_id"].astype(str))
            )
            train_ids, validation_ids = _make_validation_split(
                outer_training,
                fold_number=fold_number,
                validation_fraction=validation_fraction,
                random_seed=random_seed,
            )
            fold = FoldSplit(
                fold_number=fold_number,
                train_battery_ids=train_ids,
                validation_battery_ids=validation_ids,
                test_battery_ids=test_ids,
            )
            _validate_fold_disjointness(fold)
            folds.append(fold)
    except ValueError as exc:
        if "outer training fold" in str(exc):
            raise
        raise ValueError(
            "battery event classes cannot support the requested stratified "
            "folds"
        ) from exc

    all_batteries = set(batteries["battery_id"].astype(str))
    test_assignments = [
        battery_id
        for fold in folds
        for battery_id in fold.test_battery_ids
    ]
    if set(test_assignments) != all_batteries or len(test_assignments) != len(
        set(test_assignments)
    ):
        raise RuntimeError(
            "every battery must occur in exactly one outer test fold"
        )

    event_by_battery = batteries.set_index("battery_id")[
        "event_observed"
    ].astype(bool)
    event_counts = [
        int(event_by_battery.loc[list(fold.test_battery_ids)].sum())
        for fold in folds
    ]
    if max(event_counts) - min(event_counts) > 1:
        raise RuntimeError("outer test event counts are not stratified")
    return folds


def _validate_fold_disjointness(fold: FoldSplit) -> None:
    train = set(fold.train_battery_ids)
    validation = set(fold.validation_battery_ids)
    test = set(fold.test_battery_ids)
    if train & validation or train & test or validation & test:
        raise RuntimeError(
            f"battery overlap was found in fold {fold.fold_number}"
        )


def _rows_for_batteries(
    dataset: pd.DataFrame, battery_ids: Sequence[str]
) -> pd.DataFrame:
    identifiers = set(str(value) for value in battery_ids)
    return dataset.loc[
        dataset["battery_id"].astype(str).isin(identifiers)
    ].copy()


def fit_fold_scaler(
    dataset: pd.DataFrame,
    train_battery_ids: Sequence[str],
    *,
    feature_names: Sequence[str] = FEATURE_COLUMNS,
) -> StandardScaler:
    """Fit a scaler exclusively on rows from the fold's training batteries."""
    train_rows = _rows_for_batteries(dataset, train_battery_ids)
    if train_rows.empty:
        raise ValueError("training battery split contains no landmarks")
    scaler = StandardScaler()
    scaler.fit(train_rows.loc[:, feature_names].astype(float))
    return scaler


def _fold_tensors(
    frame: pd.DataFrame,
    scaler: StandardScaler,
    *,
    feature_names: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    features = scaler.transform(frame.loc[:, feature_names].astype(float))
    durations = frame["remaining_observed_duration"].to_numpy(
        dtype=np.int64, copy=True
    )
    events = frame["event_observed"].to_numpy(dtype=bool, copy=True)
    weights = frame["sample_weight"].to_numpy(
        dtype=np.float32, copy=True
    )
    return (
        torch.as_tensor(features, dtype=torch.float32),
        torch.as_tensor(durations, dtype=torch.long),
        torch.as_tensor(events, dtype=torch.bool),
        torch.as_tensor(weights, dtype=torch.float32),
    )


def _weighted_loss(
    model: nn.Module,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    config: TrainingConfig,
) -> torch.Tensor:
    features, durations, events, weights = tensors
    logits = model(features)
    return discrete_time_survival_nll(
        logits,
        durations,
        events,
        sample_weight=weights,
        interval_width=config.interval_width,
        maximum_horizon=config.maximum_horizon,
        number_of_intervals=config.number_of_intervals,
    )


def train_one_fold(
    train_rows: pd.DataFrame,
    validation_rows: pd.DataFrame,
    scaler: StandardScaler,
    *,
    fold_number: int,
    config: TrainingConfig = TrainingConfig(),
    feature_names: Sequence[str] = FEATURE_COLUMNS,
    model_factory: Callable[[], nn.Module] | None = None,
) -> FoldTrainingResult:
    """Train one full-batch fold and restore its lowest-validation-loss state."""
    if train_rows.empty or validation_rows.empty:
        raise ValueError("training and validation rows must both be nonempty")
    seed_everything(config.random_seed)
    train_tensors = _fold_tensors(
        train_rows, scaler, feature_names=feature_names
    )
    validation_tensors = _fold_tensors(
        validation_rows, scaler, feature_names=feature_names
    )
    if model_factory is None:
        model_factory = lambda: DiscreteTimeSurvivalMLP(
            number_of_features=len(feature_names),
            number_of_intervals=config.number_of_intervals,
        )
    model = model_factory()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_epoch = 0
    best_validation_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    early_stopping_reference = float("inf")
    epochs_without_improvement = 0
    history_rows: list[dict[str, object]] = []

    for epoch in range(1, config.maximum_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        training_loss = _weighted_loss(
            model, train_tensors, config=config
        )
        training_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_loss = _weighted_loss(
                model, validation_tensors, config=config
            )
        training_loss_value = float(training_loss.detach().cpu())
        validation_loss_value = float(validation_loss.detach().cpu())
        history_rows.append(
            {
                "fold_number": fold_number,
                "epoch": epoch,
                "training_loss": training_loss_value,
                "validation_loss": validation_loss_value,
                "is_best_epoch": False,
                "metric_scope": EXPLORATORY_METRIC_SCOPE,
            }
        )

        if validation_loss_value < best_validation_loss:
            best_epoch = epoch
            best_validation_loss = validation_loss_value
            best_state = copy.deepcopy(model.state_dict())

        if (
            validation_loss_value
            < early_stopping_reference - config.minimum_improvement
        ):
            early_stopping_reference = validation_loss_value
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.early_stopping_patience:
                break

    if best_state is None:
        raise RuntimeError("training did not produce a finite best model state")
    model.load_state_dict(best_state)
    history = pd.DataFrame(history_rows, columns=TRAINING_HISTORY_COLUMNS)
    history.loc[
        history["epoch"].eq(best_epoch), "is_best_epoch"
    ] = True
    return FoldTrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_validation_loss,
    )


def _predict_test_rows(
    model: nn.Module,
    test_rows: pd.DataFrame,
    scaler: StandardScaler,
    *,
    fold_number: int,
    config: TrainingConfig,
    feature_names: Sequence[str],
) -> tuple[pd.DataFrame, float]:
    tensors = _fold_tensors(
        test_rows, scaler, feature_names=feature_names
    )
    model.eval()
    with torch.no_grad():
        logits = model(tensors[0])
        test_loss = discrete_time_survival_nll(
            logits,
            tensors[1],
            tensors[2],
            sample_weight=tensors[3],
            interval_width=config.interval_width,
            maximum_horizon=config.maximum_horizon,
            number_of_intervals=config.number_of_intervals,
        )
        survival = logits_to_survival(logits)
        median_rul = median_rul_from_survival(
            survival,
            interval_width=config.interval_width,
            maximum_horizon=config.maximum_horizon,
        )
        expected_rul = expected_rul_from_survival(
            survival,
            interval_width=config.interval_width,
            maximum_horizon=config.maximum_horizon,
        )
        probabilities = {
            horizon: event_probability_by_horizon(
                survival,
                horizon,
                interval_width=config.interval_width,
                maximum_horizon=config.maximum_horizon,
            )
            for horizon in PREDICTION_HORIZONS
        }

    predictions = pd.DataFrame(
        {
            "battery_id": test_rows["battery_id"].astype(str).to_numpy(),
            "prediction_cycle": test_rows[
                "prediction_cycle"
            ].to_numpy(dtype=np.int64),
            "fold_number": fold_number,
            "event_observed": test_rows[
                "event_observed"
            ].to_numpy(dtype=bool),
            "remaining_observed_duration": test_rows[
                "remaining_observed_duration"
            ].to_numpy(dtype=np.int64),
            "predicted_median_rul": median_rul.cpu().numpy(),
            "predicted_restricted_expected_rul": expected_rul.cpu().numpy(),
            **{
                f"event_probability_{horizon}": values.cpu().numpy()
                for horizon, values in probabilities.items()
            },
        },
        columns=OOF_PREDICTION_COLUMNS,
    )
    return predictions, float(test_loss.cpu())


def _event_landmark_mae(
    predictions: pd.DataFrame,
    test_rows: pd.DataFrame,
    prediction_column: str,
) -> float:
    event_mask = predictions["event_observed"].astype(bool)
    if not event_mask.any():
        return float("nan")
    weights = test_rows["sample_weight"].to_numpy(dtype=float)[event_mask]
    errors = np.abs(
        predictions.loc[event_mask, prediction_column].to_numpy(dtype=float)
        - predictions.loc[
            event_mask, "remaining_observed_duration"
        ].to_numpy(dtype=float)
    )
    return float(np.average(errors, weights=weights))


def _event_battery_count(
    dataset: pd.DataFrame, battery_ids: Sequence[str]
) -> int:
    rows = _rows_for_batteries(dataset, battery_ids)
    return int(
        rows.groupby("battery_id")["event_observed"].first().astype(bool).sum()
    )


def _checkpoint_payload(
    training: FoldTrainingResult,
    fold: FoldSplit,
    config: TrainingConfig,
    feature_names: Sequence[str],
) -> dict[str, object]:
    return {
        "model_state_dict": training.model.state_dict(),
        "feature_names": list(feature_names),
        "interval_width": config.interval_width,
        "maximum_horizon": config.maximum_horizon,
        "number_of_intervals": config.number_of_intervals,
        "fold_number": fold.fold_number,
        "random_seed": config.random_seed,
        "best_epoch": training.best_epoch,
        "best_validation_loss": training.best_validation_loss,
        "train_battery_ids": list(fold.train_battery_ids),
        "validation_battery_ids": list(fold.validation_battery_ids),
        "test_battery_ids": list(fold.test_battery_ids),
    }


def train_grouped_cross_validation(
    dataset: pd.DataFrame,
    *,
    model_directory: Path,
    oof_predictions_path: Path,
    fold_metrics_path: Path,
    training_history_path: Path,
    config: TrainingConfig = TrainingConfig(),
    feature_names: Sequence[str] = FEATURE_COLUMNS,
) -> CrossValidationResult:
    """Fit all grouped folds and write checkpoints, scalers, and parquet data."""
    if tuple(feature_names) != tuple(FEATURE_COLUMNS):
        raise ValueError(
            "feature_names must exactly match FEATURE_COLUMNS in order"
        )
    validate_training_dataset(dataset)
    seed_everything(config.random_seed)
    folds = make_grouped_folds(
        dataset,
        number_of_folds=config.number_of_folds,
        validation_fraction=config.validation_fraction,
        random_seed=config.random_seed,
    )
    model_directory.mkdir(parents=True, exist_ok=True)
    oof_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    fold_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    training_history_path.parent.mkdir(parents=True, exist_ok=True)

    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    history_frames: list[pd.DataFrame] = []
    checkpoint_paths: list[Path] = []
    scaler_paths: list[Path] = []

    for fold in folds:
        train_rows = _rows_for_batteries(
            dataset, fold.train_battery_ids
        )
        validation_rows = _rows_for_batteries(
            dataset, fold.validation_battery_ids
        )
        test_rows = _rows_for_batteries(dataset, fold.test_battery_ids)
        scaler = fit_fold_scaler(
            dataset,
            fold.train_battery_ids,
            feature_names=feature_names,
        )
        scaler_path = (
            model_directory / f"fold_{fold.fold_number:02d}_scaler.joblib"
        )
        joblib.dump(scaler, scaler_path)
        scaler_paths.append(scaler_path)

        training = train_one_fold(
            train_rows,
            validation_rows,
            scaler,
            fold_number=fold.fold_number,
            config=config,
            feature_names=feature_names,
        )
        history_frames.append(training.history)
        checkpoint_path = (
            model_directory / f"fold_{fold.fold_number:02d}_checkpoint.pt"
        )
        torch.save(
            _checkpoint_payload(
                training, fold, config, feature_names
            ),
            checkpoint_path,
        )
        checkpoint_paths.append(checkpoint_path)

        predictions, test_loss = _predict_test_rows(
            training.model,
            test_rows,
            scaler,
            fold_number=fold.fold_number,
            config=config,
            feature_names=feature_names,
        )
        prediction_frames.append(predictions)
        metric_rows.append(
            {
                "fold_number": fold.fold_number,
                "metric_scope": EXPLORATORY_METRIC_SCOPE,
                "weighted_test_nll": test_loss,
                "event_landmark_mae_expected_rul": _event_landmark_mae(
                    predictions,
                    test_rows,
                    "predicted_restricted_expected_rul",
                ),
                "event_landmark_mae_median_rul": _event_landmark_mae(
                    predictions,
                    test_rows,
                    "predicted_median_rul",
                ),
                "best_epoch": training.best_epoch,
                "best_validation_loss": training.best_validation_loss,
                "train_battery_count": len(fold.train_battery_ids),
                "validation_battery_count": len(
                    fold.validation_battery_ids
                ),
                "test_battery_count": len(fold.test_battery_ids),
                "train_event_battery_count": _event_battery_count(
                    dataset, fold.train_battery_ids
                ),
                "validation_event_battery_count": _event_battery_count(
                    dataset, fold.validation_battery_ids
                ),
                "test_event_battery_count": _event_battery_count(
                    dataset, fold.test_battery_ids
                ),
            }
        )

    oof_predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        .sort_values(["battery_id", "prediction_cycle"])
        .reset_index(drop=True)
        .loc[:, OOF_PREDICTION_COLUMNS]
    )
    fold_metrics = pd.DataFrame(
        metric_rows, columns=FOLD_METRIC_COLUMNS
    )
    training_history = pd.concat(
        history_frames, ignore_index=True
    ).loc[:, TRAINING_HISTORY_COLUMNS]

    expected_test_ids = {
        battery_id
        for fold in folds
        for battery_id in fold.test_battery_ids
    }
    if set(oof_predictions["battery_id"]) != expected_test_ids:
        raise RuntimeError("OOF predictions do not cover all test batteries")
    expected_rows = (
        dataset.assign(battery_id=dataset["battery_id"].astype(str))
        .sort_values(["battery_id", "prediction_cycle"])
        .reset_index(drop=True)
    )
    if len(oof_predictions) != len(expected_rows) or not np.array_equal(
        oof_predictions["battery_id"].to_numpy(),
        expected_rows["battery_id"].to_numpy(),
    ):
        raise RuntimeError(
            "OOF predictions are not exactly one prediction per test landmark"
        )

    oof_predictions.to_parquet(oof_predictions_path, index=False)
    fold_metrics.to_parquet(fold_metrics_path, index=False)
    training_history.to_parquet(training_history_path, index=False)
    return CrossValidationResult(
        folds=folds,
        oof_predictions=oof_predictions,
        fold_metrics=fold_metrics,
        training_history=training_history,
        checkpoint_paths=checkpoint_paths,
        scaler_paths=scaler_paths,
    )
