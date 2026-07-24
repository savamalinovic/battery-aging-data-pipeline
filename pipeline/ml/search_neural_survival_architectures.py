"""Leakage-safe nested architecture selection for neural survival models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS
from pipeline.ml.discrete_time_survival import (
    DiscreteTimeSurvivalMLP,
    model_parameter_count,
)
from pipeline.ml.train_neural_survival import (
    EXPLORATORY_METRIC_SCOPE,
    OOF_PREDICTION_COLUMNS,
    FoldSplit,
    FoldTrainingResult,
    TrainingConfig,
    _checkpoint_payload,
    _event_battery_count,
    _event_landmark_mae,
    _predict_test_rows,
    _rows_for_batteries,
    fit_fold_scaler,
    make_grouped_folds,
    seed_everything,
    train_one_fold,
    validate_training_dataset,
)


SELECTION_TOLERANCE = 1e-8


@dataclass(frozen=True)
class ArchitectureCandidate:
    """One fixed neural architecture and learning-rate candidate."""

    candidate_id: str
    hidden_layers: tuple[int, ...]
    dropout: float
    learning_rate: float


ARCHITECTURE_CANDIDATES = (
    ArchitectureCandidate("linear_lr1e3", (), 0.0, 0.001),
    ArchitectureCandidate("hidden8_lr1e3", (8,), 0.0, 0.001),
    ArchitectureCandidate(
        "hidden8_dropout_lr1e3", (8,), 0.2, 0.001
    ),
    ArchitectureCandidate(
        "hidden16_8_lr1e3", (16, 8), 0.0, 0.001
    ),
    ArchitectureCandidate(
        "hidden16_8_dropout_lr1e3", (16, 8), 0.2, 0.001
    ),
    ArchitectureCandidate(
        "hidden16_8_dropout_lr3e4", (16, 8), 0.2, 0.0003
    ),
    ArchitectureCandidate(
        "hidden32_16_dropout_lr1e3", (32, 16), 0.2, 0.001
    ),
)

ARCHITECTURE_SEARCH_COLUMNS = (
    "fold_number",
    "candidate_id",
    "random_seed",
    "hidden_layers",
    "dropout",
    "learning_rate",
    "trainable_parameter_count",
    "best_epoch",
    "best_validation_nll",
    "selected_for_fold",
)

SELECTED_MODEL_COLUMNS = (
    "selected_candidate_id",
    "selected_hidden_layers",
    "selected_dropout",
    "selected_learning_rate",
    "selected_parameter_count",
)

SELECTED_OOF_PREDICTION_COLUMNS = (
    *OOF_PREDICTION_COLUMNS,
    *SELECTED_MODEL_COLUMNS,
)

SELECTED_FOLD_METRIC_COLUMNS = (
    "fold_number",
    "metric_scope",
    "selected_candidate_id",
    "selected_hidden_layers",
    "selected_dropout",
    "selected_learning_rate",
    "selected_parameter_count",
    "random_seed",
    "weighted_test_nll",
    "event_landmark_mae_expected_rul",
    "event_landmark_mae_median_rul",
    "best_epoch",
    "best_validation_nll",
    "train_battery_count",
    "validation_battery_count",
    "test_battery_count",
    "train_event_battery_count",
    "validation_event_battery_count",
    "test_event_battery_count",
)


@dataclass
class ArchitectureSearchResult:
    """In-memory outputs from fold-local architecture selection."""

    folds: list[FoldSplit]
    architecture_search: pd.DataFrame
    fold_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame
    selected_checkpoint_paths: list[Path]
    selected_scaler_paths: list[Path]
    selected_metadata_paths: list[Path]
    selected_history_paths: list[Path]


def candidate_parameter_count(
    candidate: ArchitectureCandidate,
    *,
    number_of_features: int = len(FEATURE_COLUMNS),
    number_of_intervals: int = 20,
) -> int:
    """Return the candidate's exact trainable parameter count."""
    model = DiscreteTimeSurvivalMLP(
        number_of_features=number_of_features,
        number_of_intervals=number_of_intervals,
        hidden_layers=candidate.hidden_layers,
        dropout=candidate.dropout,
    )
    return model_parameter_count(model)


def candidate_random_seed(
    base_seed: int,
    fold_number: int,
    candidate_id: str,
) -> int:
    """Return the documented stable seed used for a fold/candidate fit.

    The current controlled experiment deliberately gives every candidate and
    fold the same seed as the original model. This reduces avoidable
    initialization-policy differences and exactly preserves the existing
    deterministic convention.
    """
    if fold_number <= 0:
        raise ValueError("fold_number must be positive")
    if not candidate_id:
        raise ValueError("candidate_id must be nonempty")
    return int(base_seed)


def _validate_candidates(
    candidates: Sequence[ArchitectureCandidate],
) -> tuple[ArchitectureCandidate, ...]:
    values = tuple(candidates)
    if not values:
        raise ValueError("at least one architecture candidate is required")
    identifiers = [candidate.candidate_id for candidate in values]
    if any(not identifier for identifier in identifiers):
        raise ValueError("candidate_id must be nonempty")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("candidate_id values must be unique")
    for candidate in values:
        if candidate.learning_rate <= 0:
            raise ValueError("candidate learning_rate must be positive")
        candidate_parameter_count(candidate)
    return values


def select_candidate_id(
    candidate_results: pd.DataFrame,
    *,
    tolerance: float = SELECTION_TOLERANCE,
) -> str:
    """Select by validation NLL, then parameter count, never test metrics."""
    required = {
        "candidate_id",
        "best_validation_nll",
        "trainable_parameter_count",
    }
    missing = sorted(required.difference(candidate_results.columns))
    if missing:
        raise ValueError(
            "candidate results are missing required columns: "
            + ", ".join(missing)
        )
    if candidate_results.empty:
        raise ValueError("candidate results are empty")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative")
    validation_nll = pd.to_numeric(
        candidate_results["best_validation_nll"], errors="coerce"
    )
    parameter_count = pd.to_numeric(
        candidate_results["trainable_parameter_count"], errors="coerce"
    )
    if not np.isfinite(validation_nll).all():
        raise ValueError("best_validation_nll must be finite")
    if (
        not np.isfinite(parameter_count).all()
        or (parameter_count <= 0).any()
    ):
        raise ValueError("trainable_parameter_count must be finite and positive")

    minimum_nll = float(validation_nll.min())
    tied = candidate_results.loc[
        validation_nll.le(minimum_nll + tolerance)
    ].copy()
    tied["_parameter_count"] = parameter_count.loc[tied.index]
    selected = tied.sort_values(
        ["_parameter_count", "candidate_id"],
        kind="stable",
    ).iloc[0]
    return str(selected["candidate_id"])


def validate_selected_oof_predictions(
    dataset: pd.DataFrame,
    predictions: pd.DataFrame,
) -> None:
    """Require one prediction for every landmark key and no other keys."""
    join_columns = ["battery_id", "prediction_cycle"]
    missing = sorted(
        set(join_columns).difference(predictions.columns)
    )
    if missing:
        raise ValueError(
            "selected OOF predictions are missing join columns: "
            + ", ".join(missing)
        )

    expected = dataset.loc[:, join_columns].copy()
    actual = predictions.loc[:, join_columns].copy()
    for frame in (expected, actual):
        frame["battery_id"] = frame["battery_id"].astype(str)
        frame["prediction_cycle"] = pd.to_numeric(
            frame["prediction_cycle"], errors="raise"
        ).astype(np.int64)

    if expected.duplicated(join_columns).any():
        raise ValueError("landmark dataset contains duplicate join keys")
    if actual.duplicated(join_columns).any():
        raise ValueError("selected OOF predictions contain duplicate join keys")

    expected_keys = set(expected.itertuples(index=False, name=None))
    actual_keys = set(actual.itertuples(index=False, name=None))
    missing_keys = expected_keys.difference(actual_keys)
    extra_keys = actual_keys.difference(expected_keys)
    if missing_keys:
        raise ValueError(
            f"selected OOF predictions are missing {len(missing_keys)} landmarks"
        )
    if extra_keys:
        raise ValueError(
            f"selected OOF predictions contain {len(extra_keys)} extra landmarks"
        )
    if len(actual) != len(expected):
        raise ValueError(
            "selected OOF predictions must contain every landmark exactly once"
        )


def _candidate_model(
    candidate: ArchitectureCandidate,
    *,
    number_of_features: int,
    number_of_intervals: int,
) -> DiscreteTimeSurvivalMLP:
    return DiscreteTimeSurvivalMLP(
        number_of_features=number_of_features,
        number_of_intervals=number_of_intervals,
        hidden_layers=candidate.hidden_layers,
        dropout=candidate.dropout,
    )


def _selected_prediction_metadata(
    predictions: pd.DataFrame,
    candidate: ArchitectureCandidate,
    parameter_count: int,
) -> pd.DataFrame:
    result = predictions.copy()
    result["selected_candidate_id"] = candidate.candidate_id
    result["selected_hidden_layers"] = [
        list(candidate.hidden_layers) for _ in range(len(result))
    ]
    result["selected_dropout"] = candidate.dropout
    result["selected_learning_rate"] = candidate.learning_rate
    result["selected_parameter_count"] = parameter_count
    return result.loc[:, SELECTED_OOF_PREDICTION_COLUMNS]


def _write_selected_fold_artifacts(
    *,
    output_directory: Path,
    fold: FoldSplit,
    candidate: ArchitectureCandidate,
    parameter_count: int,
    candidate_seed: int,
    training: FoldTrainingResult,
    scaler: object,
    config: TrainingConfig,
    feature_names: Sequence[str],
) -> tuple[Path, Path, Path, Path]:
    fold_directory = output_directory / f"fold_{fold.fold_number}"
    fold_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = fold_directory / "selected_model_checkpoint.pt"
    scaler_path = fold_directory / "fitted_scaler.joblib"
    metadata_path = fold_directory / "model_config_metadata.json"
    history_path = fold_directory / "training_history.parquet"

    candidate_config = replace(
        config,
        learning_rate=candidate.learning_rate,
        random_seed=candidate_seed,
    )
    checkpoint = _checkpoint_payload(
        training,
        fold,
        candidate_config,
        feature_names,
    )
    checkpoint.update(
        {
            "candidate_id": candidate.candidate_id,
            "hidden_layers": list(candidate.hidden_layers),
            "dropout": candidate.dropout,
            "learning_rate": candidate.learning_rate,
            "trainable_parameter_count": parameter_count,
        }
    )
    torch.save(checkpoint, checkpoint_path)
    joblib.dump(scaler, scaler_path)

    metadata = {
        "candidate_id": candidate.candidate_id,
        "hidden_layers": list(candidate.hidden_layers),
        "dropout": candidate.dropout,
        "learning_rate": candidate.learning_rate,
        "trainable_parameter_count": parameter_count,
        "random_seed": candidate_seed,
        "fold_number": fold.fold_number,
        "best_epoch": training.best_epoch,
        "best_validation_nll": training.best_validation_loss,
        "feature_names": list(feature_names),
        "train_battery_ids": list(fold.train_battery_ids),
        "validation_battery_ids": list(fold.validation_battery_ids),
        "test_battery_ids": list(fold.test_battery_ids),
        "training_config": asdict(candidate_config),
        "selection_metric": "best_validation_nll",
        "selection_tolerance": SELECTION_TOLERANCE,
        "test_data_used_for_selection": False,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    history = training.history.copy()
    history.insert(1, "candidate_id", candidate.candidate_id)
    history.insert(2, "random_seed", candidate_seed)
    history["hidden_layers"] = [
        list(candidate.hidden_layers) for _ in range(len(history))
    ]
    history["dropout"] = candidate.dropout
    history["learning_rate"] = candidate.learning_rate
    history["trainable_parameter_count"] = parameter_count
    history.to_parquet(history_path, index=False)
    return checkpoint_path, scaler_path, metadata_path, history_path


def run_architecture_search(
    dataset: pd.DataFrame,
    *,
    model_directory: Path,
    architecture_search_path: Path,
    fold_metrics_path: Path,
    oof_predictions_path: Path,
    config: TrainingConfig = TrainingConfig(),
    candidates: Sequence[ArchitectureCandidate] = ARCHITECTURE_CANDIDATES,
    feature_names: Sequence[str] = FEATURE_COLUMNS,
) -> ArchitectureSearchResult:
    """Select one architecture per outer fold using validation batteries only."""
    if tuple(feature_names) != tuple(FEATURE_COLUMNS):
        raise ValueError(
            "feature_names must exactly match FEATURE_COLUMNS in order"
        )
    validate_training_dataset(dataset)
    candidate_values = _validate_candidates(candidates)
    seed_everything(config.random_seed)
    folds = make_grouped_folds(
        dataset,
        number_of_folds=config.number_of_folds,
        validation_fraction=config.validation_fraction,
        random_seed=config.random_seed,
    )

    model_directory.mkdir(parents=True, exist_ok=True)
    for output_path in (
        architecture_search_path,
        fold_metrics_path,
        oof_predictions_path,
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    search_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    checkpoint_paths: list[Path] = []
    scaler_paths: list[Path] = []
    metadata_paths: list[Path] = []
    history_paths: list[Path] = []

    for fold in folds:
        train_rows = _rows_for_batteries(
            dataset, fold.train_battery_ids
        )
        validation_rows = _rows_for_batteries(
            dataset, fold.validation_battery_ids
        )
        scaler = fit_fold_scaler(
            dataset,
            fold.train_battery_ids,
            feature_names=feature_names,
        )

        fold_trainings: dict[str, FoldTrainingResult] = {}
        fold_candidates = {candidate.candidate_id: candidate for candidate in candidate_values}
        fold_parameter_counts: dict[str, int] = {}
        fold_search_indices: list[int] = []

        for candidate in candidate_values:
            candidate_seed = candidate_random_seed(
                config.random_seed,
                fold.fold_number,
                candidate.candidate_id,
            )
            candidate_config = replace(
                config,
                learning_rate=candidate.learning_rate,
                random_seed=candidate_seed,
            )
            parameter_count = candidate_parameter_count(
                candidate,
                number_of_features=len(feature_names),
                number_of_intervals=config.number_of_intervals,
            )
            training = train_one_fold(
                train_rows,
                validation_rows,
                scaler,
                fold_number=fold.fold_number,
                config=candidate_config,
                feature_names=feature_names,
                model_factory=lambda candidate=candidate: _candidate_model(
                    candidate,
                    number_of_features=len(feature_names),
                    number_of_intervals=config.number_of_intervals,
                ),
            )
            fold_trainings[candidate.candidate_id] = training
            fold_parameter_counts[candidate.candidate_id] = parameter_count
            fold_search_indices.append(len(search_rows))
            search_rows.append(
                {
                    "fold_number": fold.fold_number,
                    "candidate_id": candidate.candidate_id,
                    "random_seed": candidate_seed,
                    "hidden_layers": list(candidate.hidden_layers),
                    "dropout": candidate.dropout,
                    "learning_rate": candidate.learning_rate,
                    "trainable_parameter_count": parameter_count,
                    "best_epoch": training.best_epoch,
                    "best_validation_nll": training.best_validation_loss,
                    "selected_for_fold": False,
                }
            )

        fold_search = pd.DataFrame(
            [search_rows[index] for index in fold_search_indices]
        )
        selected_id = select_candidate_id(fold_search)
        for index in fold_search_indices:
            search_rows[index]["selected_for_fold"] = (
                search_rows[index]["candidate_id"] == selected_id
            )

        selected_candidate = fold_candidates[selected_id]
        selected_training = fold_trainings[selected_id]
        selected_parameter_count = fold_parameter_counts[selected_id]
        selected_seed = candidate_random_seed(
            config.random_seed,
            fold.fold_number,
            selected_id,
        )

        # Outer-test rows are first used only after validation-only selection.
        test_rows = _rows_for_batteries(dataset, fold.test_battery_ids)
        selected_config = replace(
            config,
            learning_rate=selected_candidate.learning_rate,
            random_seed=selected_seed,
        )
        predictions, test_nll = _predict_test_rows(
            selected_training.model,
            test_rows,
            scaler,
            fold_number=fold.fold_number,
            config=selected_config,
            feature_names=feature_names,
        )
        predictions = _selected_prediction_metadata(
            predictions,
            selected_candidate,
            selected_parameter_count,
        )
        prediction_frames.append(predictions)
        metric_rows.append(
            {
                "fold_number": fold.fold_number,
                "metric_scope": EXPLORATORY_METRIC_SCOPE,
                "selected_candidate_id": selected_id,
                "selected_hidden_layers": list(
                    selected_candidate.hidden_layers
                ),
                "selected_dropout": selected_candidate.dropout,
                "selected_learning_rate": (
                    selected_candidate.learning_rate
                ),
                "selected_parameter_count": selected_parameter_count,
                "random_seed": selected_seed,
                "weighted_test_nll": test_nll,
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
                "best_epoch": selected_training.best_epoch,
                "best_validation_nll": (
                    selected_training.best_validation_loss
                ),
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

        paths = _write_selected_fold_artifacts(
            output_directory=model_directory,
            fold=fold,
            candidate=selected_candidate,
            parameter_count=selected_parameter_count,
            candidate_seed=selected_seed,
            training=selected_training,
            scaler=scaler,
            config=config,
            feature_names=feature_names,
        )
        checkpoint_paths.append(paths[0])
        scaler_paths.append(paths[1])
        metadata_paths.append(paths[2])
        history_paths.append(paths[3])

    architecture_search = pd.DataFrame(
        search_rows, columns=ARCHITECTURE_SEARCH_COLUMNS
    )
    fold_metrics = pd.DataFrame(
        metric_rows, columns=SELECTED_FOLD_METRIC_COLUMNS
    )
    oof_predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        .sort_values(["battery_id", "prediction_cycle"])
        .reset_index(drop=True)
        .loc[:, SELECTED_OOF_PREDICTION_COLUMNS]
    )
    validate_selected_oof_predictions(dataset, oof_predictions)

    architecture_search.to_parquet(architecture_search_path, index=False)
    fold_metrics.to_parquet(fold_metrics_path, index=False)
    oof_predictions.to_parquet(oof_predictions_path, index=False)
    return ArchitectureSearchResult(
        folds=folds,
        architecture_search=architecture_search,
        fold_metrics=fold_metrics,
        oof_predictions=oof_predictions,
        selected_checkpoint_paths=checkpoint_paths,
        selected_scaler_paths=scaler_paths,
        selected_metadata_paths=metadata_paths,
        selected_history_paths=history_paths,
    )


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"

    def display(value: object) -> str:
        if isinstance(value, (list, tuple, np.ndarray)):
            return "[" + ", ".join(str(item) for item in value) + "]"
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.6f}"
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join(display(value) for value in values) + " |"
        )
    return "\n".join(lines)


def _aggregate_fold_metrics(
    metrics: pd.DataFrame,
    *,
    label: str,
    validation_column: str,
) -> pd.DataFrame:
    columns = [
        "weighted_test_nll",
        "event_landmark_mae_expected_rul",
        "event_landmark_mae_median_rul",
        validation_column,
    ]
    return pd.DataFrame(
        [
            {
                "model": label,
                "metric": column,
                "fold mean": metrics[column].mean(),
                "fold sample standard deviation": metrics[column].std(ddof=1),
            }
            for column in columns
        ]
    )


def write_architecture_search_report(
    dataset: pd.DataFrame,
    result: ArchitectureSearchResult,
    original_fold_metrics: pd.DataFrame,
    output_path: Path,
    *,
    candidates: Sequence[ArchitectureCandidate] = ARCHITECTURE_CANDIDATES,
) -> None:
    """Write the complete exploratory architecture-selection report."""
    candidate_rows = [
        {
            "candidate_id": candidate.candidate_id,
            "hidden_layers": list(candidate.hidden_layers),
            "dropout": candidate.dropout,
            "learning_rate": candidate.learning_rate,
            "trainable_parameters": candidate_parameter_count(candidate),
        }
        for candidate in candidates
    ]
    fold_rows = [
        {
            "fold": fold.fold_number,
            "train batteries": ", ".join(fold.train_battery_ids),
            "validation batteries": ", ".join(
                fold.validation_battery_ids
            ),
            "test batteries": ", ".join(fold.test_battery_ids),
        }
        for fold in result.folds
    ]
    search_display = result.architecture_search.rename(
        columns={
            "fold_number": "fold",
            "trainable_parameter_count": "parameters",
            "best_validation_nll": "best validation NLL",
            "selected_for_fold": "selected",
        }
    )
    selected_display = result.fold_metrics.rename(
        columns={
            "fold_number": "fold",
            "selected_candidate_id": "selected candidate",
            "weighted_test_nll": "test NLL",
            "event_landmark_mae_expected_rul": "event expected-RUL MAE",
            "event_landmark_mae_median_rul": "event median-RUL MAE",
            "best_validation_nll": "best validation NLL",
        }
    ).loc[
        :,
        [
            "fold",
            "selected candidate",
            "best_epoch",
            "best validation NLL",
            "test NLL",
            "event expected-RUL MAE",
            "event median-RUL MAE",
        ],
    ]
    selection_counts = (
        result.fold_metrics["selected_candidate_id"]
        .value_counts()
        .reindex(
            [candidate.candidate_id for candidate in candidates],
            fill_value=0,
        )
        .rename_axis("candidate_id")
        .reset_index(name="folds selected")
    )
    selected_aggregate = _aggregate_fold_metrics(
        result.fold_metrics,
        label="fold-selected architecture",
        validation_column="best_validation_nll",
    )
    original_aggregate = _aggregate_fold_metrics(
        original_fold_metrics,
        label="original 16 -> 8 model",
        validation_column="best_validation_loss",
    )
    comparison = pd.concat(
        [selected_aggregate, original_aggregate],
        ignore_index=True,
    )
    battery_weighted_nll = np.average(
        result.fold_metrics["weighted_test_nll"],
        weights=result.fold_metrics["test_battery_count"],
    )
    event_expected_mae = result.fold_metrics[
        "event_landmark_mae_expected_rul"
    ].mean()
    event_median_mae = result.fold_metrics[
        "event_landmark_mae_median_rul"
    ].mean()
    battery_count = dataset["battery_id"].nunique()
    event_count = int(
        dataset.groupby("battery_id")["event_observed"].first().sum()
    )
    selected_ids = result.fold_metrics["selected_candidate_id"].unique()
    architecture_interpretation = (
        "Different folds selected different architectures. That is expected "
        "with these small validation groups; no single global architecture "
        "is inferred from the outer-test results."
        if len(selected_ids) > 1
        else "All folds happened to select the same candidate, but this small "
        "experiment still does not establish a stable global architecture."
    )

    lines = [
        "# Exploratory neural survival architecture search",
        "",
        "## Scope and leakage controls",
        "",
        "This is a controlled exploratory model-selection experiment. The "
        "survival target, cohort, landmark dataset, production pipeline, "
        "dashboard, and AWS code were not changed.",
        "",
        "Within each outer fold, the scaler was fit only on training "
        "batteries; every candidate was trained only on training batteries; "
        "early stopping and candidate selection used only validation "
        "batteries. Outer-test batteries were first evaluated after the "
        "candidate had been selected. No test metric was computed for a "
        "non-selected candidate, and test results were never used to choose "
        "an architecture, epoch, scaler, or hyperparameter.",
        "",
        f"**Warning:** only {battery_count} batteries and {event_count} event "
        "batteries exist. The 368 landmarks are correlated repeated "
        "observations, not independent experiments.",
        "",
        "**Warning:** architecture selection is unstable with validation "
        "sets of only five batteries. The selected architecture can change "
        "because of a few battery trajectories and should not be treated as "
        "production-ready.",
        "",
        "## Fixed candidates",
        "",
        "All candidates used AdamW, weight decay 0.001, full-batch training, "
        "at most 500 epochs, early-stopping patience 50, and deterministic "
        "seed 42. The output remained 20 discrete-hazard logits.",
        "",
        _markdown_table(pd.DataFrame(candidate_rows)),
        "",
        "## Fixed grouped fold assignments",
        "",
        _markdown_table(pd.DataFrame(fold_rows)),
        "",
        "## Validation-only candidate results",
        "",
        _markdown_table(search_display),
        "",
        "Selection used the lowest best validation NLL. Values within 1e-8 "
        "of the minimum were tied and resolved in favor of fewer trainable "
        "parameters.",
        "",
        "## Selected candidate and outer-test result by fold",
        "",
        _markdown_table(selected_display),
        "",
        architecture_interpretation,
        "",
        "## Selection frequency",
        "",
        _markdown_table(selection_counts),
        "",
        "## Aggregate selected-model OOF results",
        "",
        f"- Battery-weighted OOF test NLL: {battery_weighted_nll:.6f}",
        f"- Event-landmark expected-RUL MAE: {event_expected_mae:.6f} cycles",
        f"- Event-landmark median-RUL MAE: {event_median_mae:.6f} cycles",
        "",
        "The RUL MAEs are the mean of the five fold values; each test fold "
        "contains exactly two event batteries. Expected RUL is restricted to "
        "the existing 200-cycle horizon.",
        "",
        "## Comparison with the original 16 -> 8 model",
        "",
        _markdown_table(comparison),
        "",
        "The original comparison uses the pre-existing grouped OOF fold "
        "metrics. Fold means and sample standard deviations describe "
        "variability across these five particular held-out battery groups; "
        "they are not precise population uncertainty estimates.",
        "",
        "## Interpretation",
        "",
        "This experiment compares small architectures fairly inside each "
        "outer fold, but it does not identify a production model. With only "
        "five validation batteries per fold and ten event batteries in the "
        "entire cohort, architecture rankings and early-stopped epochs are "
        "expected to be unstable. More independent batteries and comparison "
        "with simpler survival baselines are needed before any deployment "
        "claim.",
        "",
        "Selected checkpoints, training-only scalers, metadata, and histories "
        "are stored separately under `models/neural_survival_selected/`. The "
        "original model artifacts and original OOF predictions were not "
        "overwritten.",
        "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
