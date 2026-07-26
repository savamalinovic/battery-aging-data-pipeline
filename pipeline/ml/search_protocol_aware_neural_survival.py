"""Fold-local protocol-aware neural survival model selection.

This module deliberately keeps the existing survival target, landmark rows,
weights, and grouped folds intact.  It adds only a training-only preprocessor
and a small fixed candidate search around the existing discrete-time neural
survival trainer.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from collections.abc import Callable, Mapping
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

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
    make_grouped_folds,
    seed_everything,
    train_one_fold,
    validate_training_dataset,
)


SELECTION_TOLERANCE = 1e-8
CORE_FEATURE_SET = "core_features"
CORE_PLUS_PROTOCOL_FEATURE_SET = "core_plus_protocol"
FEATURE_SET_NAMES = (CORE_FEATURE_SET, CORE_PLUS_PROTOCOL_FEATURE_SET)

PROTOCOL_NUMERIC_COLUMNS = (
    "ambient_temperature_c",
    "discharge_current_a",
    "cutoff_voltage_v",
)
PROTOCOL_CATEGORICAL_COLUMNS = ("discharge_profile_type",)
PROTOCOL_FEATURE_COLUMNS = (
    *PROTOCOL_NUMERIC_COLUMNS,
    *PROTOCOL_CATEGORICAL_COLUMNS,
)
FORBIDDEN_PROTOCOL_FEATURE_COLUMNS = (
    "battery_id",
    "experiment_group",
    "termination_type",
    "event_cycle",
    "censor_cycle",
    "remaining_observed_duration",
    "event_observed",
    "endpoint_definition",
    "validation_rule",
    "rul_cycles_actual",
    "soh",
    "eol_flag",
    "life_stage",
)

PREDICTION_HORIZONS = (10, 20, 50, 100, 200)
REQUIRED_PROTOCOL_DATA_COLUMNS = {
    "battery_id",
    "event_observed",
    "prediction_cycle",
    "remaining_observed_duration",
    "sample_weight",
    *FEATURE_COLUMNS,
    *PROTOCOL_FEATURE_COLUMNS,
}


@dataclass(frozen=True)
class ProtocolNeuralCandidate:
    """One candidate in the fixed protocol-aware search matrix."""

    candidate_id: str
    feature_set: str
    hidden_layers: tuple[int, ...]
    dropout: float
    learning_rate: float


PROTOCOL_NEURAL_CANDIDATES = (
    ProtocolNeuralCandidate(
        "core_hidden8", CORE_FEATURE_SET, (8,), 0.2, 0.001
    ),
    ProtocolNeuralCandidate(
        "core_hidden16_8", CORE_FEATURE_SET, (16, 8), 0.2, 0.001
    ),
    ProtocolNeuralCandidate(
        "protocol_hidden8",
        CORE_PLUS_PROTOCOL_FEATURE_SET,
        (8,),
        0.2,
        0.001,
    ),
    ProtocolNeuralCandidate(
        "protocol_hidden16_8",
        CORE_PLUS_PROTOCOL_FEATURE_SET,
        (16, 8),
        0.2,
        0.001,
    ),
)

# A shorter name is convenient for callers and mirrors the existing search
# module's public constant.
CANDIDATES = PROTOCOL_NEURAL_CANDIDATES

BASE_FEATURE_ORDER = tuple(FEATURE_COLUMNS)
FEATURE_SET_INPUT_ORDER = {
    CORE_FEATURE_SET: BASE_FEATURE_ORDER,
    CORE_PLUS_PROTOCOL_FEATURE_SET: (
        *BASE_FEATURE_ORDER,
        *PROTOCOL_FEATURE_COLUMNS,
    ),
}

CANDIDATE_RESULT_COLUMNS = (
    "fold_number",
    "candidate_id",
    "feature_set",
    "random_seed",
    "hidden_layers",
    "dropout",
    "learning_rate",
    "trainable_parameter_count",
    "transformed_input_dimension",
    "best_epoch",
    "best_validation_nll",
    "selected_for_fold",
)

SELECTED_OOF_MODEL_COLUMNS = (
    "selected_candidate_id",
    "selected_feature_set",
    "selected_hidden_layers",
    "selected_dropout",
    "selected_learning_rate",
    "selected_parameter_count",
    "transformed_input_dimension",
)
SELECTED_OOF_PREDICTION_COLUMNS = (
    *OOF_PREDICTION_COLUMNS,
    *SELECTED_OOF_MODEL_COLUMNS,
)

SELECTED_FOLD_METRIC_COLUMNS = (
    "fold_number",
    "metric_scope",
    "selected_candidate_id",
    "selected_feature_set",
    "selected_hidden_layers",
    "selected_dropout",
    "selected_learning_rate",
    "selected_parameter_count",
    "transformed_input_dimension",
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


def _require_protocol_columns(dataset: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_PROTOCOL_DATA_COLUMNS.difference(dataset.columns))
    if missing:
        raise ValueError(
            "survival landmark dataset is missing protocol-search columns: "
            + ", ".join(missing)
        )


def validate_protocol_dataset(dataset: pd.DataFrame) -> None:
    """Validate only input contracts; do not alter targets or landmark rows."""
    validate_training_dataset(dataset)
    _require_protocol_columns(dataset)
    for column in PROTOCOL_CATEGORICAL_COLUMNS:
        if dataset[column].empty:
            raise ValueError(f"protocol categorical column {column} is empty")


def _as_json_value(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


class _TransformedFeatureIdentity:
    """Adapter for the existing trainer after preprocessing is complete."""

    def transform(self, values: pd.DataFrame) -> np.ndarray:
        return values.to_numpy(dtype=np.float64, copy=True)


class ProtocolPreprocessor:
    """Training-only numeric/categorical preprocessing for one feature set."""

    missing_token = "__missing__"

    def __init__(self, feature_set: str) -> None:
        if feature_set not in FEATURE_SET_NAMES:
            raise ValueError(f"unknown feature set: {feature_set}")
        self.feature_set = feature_set
        self.input_feature_order = list(FEATURE_SET_INPUT_ORDER[feature_set])
        self.numeric_input_features = list(FEATURE_COLUMNS)
        if feature_set == CORE_PLUS_PROTOCOL_FEATURE_SET:
            self.numeric_input_features.extend(PROTOCOL_NUMERIC_COLUMNS)
        self.numeric_medians: dict[str, float] = {}
        self.categorical_vocabulary: dict[str, list[str]] = {}
        self.missing_indicator_definitions: list[str] = []
        self.transformed_feature_order: list[str] = []
        self.scaled_feature_order: list[str] = []
        self.scaler: StandardScaler | None = None
        self.fit_battery_ids: list[str] = []
        self.fit_row_count: int | None = None
        self._fitted = False

    def fit(self, train_rows: pd.DataFrame) -> "ProtocolPreprocessor":
        """Fit all statistics using only the supplied training rows."""
        if train_rows.empty:
            raise ValueError("cannot fit protocol preprocessing on empty rows")
        _require_protocol_columns(train_rows)
        train_ids = train_rows["battery_id"].astype(str).unique().tolist()
        self.fit_battery_ids = sorted(train_ids)
        self.fit_row_count = int(len(train_rows))

        numeric = train_rows.loc[:, self.numeric_input_features].apply(
            pd.to_numeric, errors="coerce"
        )
        medians = numeric.median(axis=0, skipna=True)
        invalid_medians = [
            name for name, value in medians.items() if not np.isfinite(value)
        ]
        if invalid_medians:
            raise ValueError(
                "numeric protocol preprocessing has no finite training median "
                "for: "
                + ", ".join(invalid_medians)
            )
        self.numeric_medians = {
            str(name): float(value) for name, value in medians.items()
        }

        transformed = pd.DataFrame(index=train_rows.index)
        for name in self.numeric_input_features:
            transformed[name] = numeric[name].fillna(self.numeric_medians[name])

        self.missing_indicator_definitions = []
        if self.feature_set == CORE_PLUS_PROTOCOL_FEATURE_SET:
            for name in PROTOCOL_NUMERIC_COLUMNS:
                indicator_name = f"{name}__missing"
                self.missing_indicator_definitions.append(indicator_name)
                transformed[indicator_name] = numeric[name].isna().astype(float)

            for name in PROTOCOL_CATEGORICAL_COLUMNS:
                values = train_rows[name].astype("string")
                vocabulary = sorted(
                    {
                        str(value)
                        for value in values.dropna().unique().tolist()
                    }
                )
                if values.isna().any():
                    vocabulary.append(self.missing_token)
                self.categorical_vocabulary[name] = vocabulary
                for category in vocabulary:
                    column_name = f"{name}={category}"
                    transformed[column_name] = (
                        values.fillna(self.missing_token)
                        .eq(category)
                        .astype(float)
                    )

        self.transformed_feature_order = list(transformed.columns)
        if self.feature_set == CORE_FEATURE_SET:
            # The core candidate has exactly the existing eleven features.
            self.transformed_feature_order = list(FEATURE_COLUMNS)
            transformed = transformed.loc[:, self.transformed_feature_order]
        self.scaled_feature_order = list(self.numeric_input_features)
        self.scaled_feature_order.extend(self.missing_indicator_definitions)
        self.scaler = StandardScaler()
        self.scaler.fit(transformed.loc[:, self.scaled_feature_order])
        self._fitted = True
        return self

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Transform rows without fitting or expanding the feature vocabulary."""
        if not self._fitted or self.scaler is None:
            raise RuntimeError("ProtocolPreprocessor must be fitted first")
        _require_protocol_columns(rows)
        numeric = rows.loc[:, self.numeric_input_features].apply(
            pd.to_numeric, errors="coerce"
        )
        transformed = pd.DataFrame(index=rows.index)
        for name in self.numeric_input_features:
            transformed[name] = numeric[name].fillna(self.numeric_medians[name])

        if self.feature_set == CORE_PLUS_PROTOCOL_FEATURE_SET:
            for name in PROTOCOL_NUMERIC_COLUMNS:
                transformed[f"{name}__missing"] = numeric[name].isna().astype(
                    float
                )
            for name in PROTOCOL_CATEGORICAL_COLUMNS:
                values = rows[name].astype("string").fillna(self.missing_token)
                for category in self.categorical_vocabulary[name]:
                    transformed[f"{name}={category}"] = (
                        values.eq(category).astype(float)
                    )

        transformed = transformed.reindex(
            columns=self.transformed_feature_order, fill_value=0.0
        )
        scaled_values = self.scaler.transform(
            transformed.loc[:, self.scaled_feature_order]
        )
        result = pd.DataFrame(
            scaled_values,
            columns=self.scaled_feature_order,
            index=rows.index,
        )
        categorical_feature_order = [
            column
            for column in self.transformed_feature_order
            if column not in self.scaled_feature_order
        ]
        for column in categorical_feature_order:
            result[column] = transformed[column].to_numpy(dtype=float)
        return result.loc[:, self.transformed_feature_order]

    def prepare(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Copy rows and replace/add model columns while preserving targets."""
        result = rows.copy()
        transformed = self.transform(rows)
        for column in self.transformed_feature_order:
            result[column] = transformed[column]
        return result

    def metadata(self) -> dict[str, object]:
        """Return JSON-safe, auditable fit metadata."""
        if not self._fitted or self.scaler is None:
            raise RuntimeError("ProtocolPreprocessor must be fitted first")
        return {
            "feature_set": self.feature_set,
            "input_feature_order": list(self.input_feature_order),
            "numeric_input_features": list(self.numeric_input_features),
            "fitted_numeric_medians": dict(self.numeric_medians),
            "scaler_statistics": {
                "mean": {
                    name: float(value)
                    for name, value in zip(
                        self.scaled_feature_order, self.scaler.mean_, strict=True
                    )
                },
                "scale": {
                    name: float(value)
                    for name, value in zip(
                        self.scaled_feature_order, self.scaler.scale_, strict=True
                    )
                },
                "var": {
                    name: float(value)
                    for name, value in zip(
                        self.scaled_feature_order, self.scaler.var_, strict=True
                    )
                },
                "n_samples_seen": int(np.asarray(self.scaler.n_samples_seen_).max()),
            },
            "scaled_feature_order": list(self.scaled_feature_order),
            "categorical_vocabulary": {
                name: list(values)
                for name, values in self.categorical_vocabulary.items()
            },
            "transformed_feature_order": list(self.transformed_feature_order),
            "missing_indicator_definitions": list(
                self.missing_indicator_definitions
            ),
            "fit_battery_ids": list(self.fit_battery_ids),
            "fit_row_count": self.fit_row_count,
            "validation_test_values_used_for_fit": False,
        }


def fit_protocol_preprocessor(
    dataset: pd.DataFrame,
    train_battery_ids: Sequence[str],
    *,
    feature_set: str,
) -> ProtocolPreprocessor:
    """Fit a preprocessor on rows from the requested training batteries only."""
    _require_protocol_columns(dataset)
    identifiers = {str(value) for value in train_battery_ids}
    train_rows = dataset.loc[
        dataset["battery_id"].astype(str).isin(identifiers)
    ].copy()
    return ProtocolPreprocessor(feature_set).fit(train_rows)


def candidate_parameter_count(
    candidate: ProtocolNeuralCandidate,
    *,
    transformed_input_dimension: int,
    number_of_intervals: int = 20,
) -> int:
    """Return the exact trainable parameter count for one input dimension."""
    model = DiscreteTimeSurvivalMLP(
        number_of_features=transformed_input_dimension,
        number_of_intervals=number_of_intervals,
        hidden_layers=candidate.hidden_layers,
        dropout=candidate.dropout,
    )
    return model_parameter_count(model)


def candidate_random_seed(
    base_seed: int, fold_number: int, candidate_id: str
) -> int:
    """Return the stable deterministic seed used for a fold/candidate fit."""
    if fold_number <= 0:
        raise ValueError("fold_number must be positive")
    if not candidate_id:
        raise ValueError("candidate_id must be nonempty")
    return int(base_seed)


def _validate_candidates(
    candidates: Sequence[ProtocolNeuralCandidate],
) -> tuple[ProtocolNeuralCandidate, ...]:
    values = tuple(candidates)
    if not values:
        raise ValueError("at least one protocol neural candidate is required")
    identifiers = [candidate.candidate_id for candidate in values]
    if any(not value for value in identifiers):
        raise ValueError("candidate_id must be nonempty")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("candidate_id values must be unique")
    for candidate in values:
        if candidate.feature_set not in FEATURE_SET_NAMES:
            raise ValueError(f"unknown feature set: {candidate.feature_set}")
        if candidate.learning_rate <= 0:
            raise ValueError("candidate learning_rate must be positive")
        if not 0.0 <= candidate.dropout < 1.0:
            raise ValueError("candidate dropout must be between zero and one")
    return values


def select_candidate_id(
    candidate_results: pd.DataFrame,
    *,
    tolerance: float = SELECTION_TOLERANCE,
) -> str:
    """Select using validation NLL and the specified deterministic tie-breaks."""
    required = {
        "candidate_id",
        "best_validation_nll",
        "trainable_parameter_count",
        "transformed_input_dimension",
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
    input_dimension = pd.to_numeric(
        candidate_results["transformed_input_dimension"], errors="coerce"
    )
    if not np.isfinite(validation_nll).all():
        raise ValueError("best_validation_nll must be finite")
    if not np.isfinite(parameter_count).all() or (parameter_count <= 0).any():
        raise ValueError("trainable_parameter_count must be finite and positive")
    if not np.isfinite(input_dimension).all() or (input_dimension <= 0).any():
        raise ValueError(
            "transformed_input_dimension must be finite and positive"
        )

    minimum_nll = float(validation_nll.min())
    tied = candidate_results.loc[
        validation_nll.le(minimum_nll + tolerance)
    ].copy()
    tied["_parameter_count"] = parameter_count.loc[tied.index]
    tied["_input_dimension"] = input_dimension.loc[tied.index]
    selected = tied.sort_values(
        ["_parameter_count", "_input_dimension", "candidate_id"],
        kind="stable",
    ).iloc[0]
    return str(selected["candidate_id"])


select_protocol_candidate_id = select_candidate_id


def validate_selected_oof_predictions(
    dataset: pd.DataFrame,
    predictions: pd.DataFrame,
) -> None:
    """Require exactly one selected prediction for every landmark key."""
    join_columns = ["battery_id", "prediction_cycle"]
    missing = sorted(set(join_columns).difference(predictions.columns))
    if missing:
        raise ValueError(
            "selected protocol OOF predictions are missing join columns: "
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
        raise ValueError("selected protocol OOF predictions contain duplicates")
    expected_keys = set(expected.itertuples(index=False, name=None))
    actual_keys = set(actual.itertuples(index=False, name=None))
    if expected_keys.difference(actual_keys):
        raise ValueError(
            "selected protocol OOF predictions are missing "
            f"{len(expected_keys.difference(actual_keys))} landmarks"
        )
    if actual_keys.difference(expected_keys):
        raise ValueError(
            "selected protocol OOF predictions contain "
            f"{len(actual_keys.difference(expected_keys))} extra landmarks"
        )
    if len(expected) != len(actual):
        raise ValueError("selected protocol OOF row count does not match landmarks")


validate_protocol_oof_predictions = validate_selected_oof_predictions


def _candidate_model(
    candidate: ProtocolNeuralCandidate,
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
    candidate: ProtocolNeuralCandidate,
    parameter_count: int,
    transformed_input_dimension: int,
) -> pd.DataFrame:
    result = predictions.copy()
    result["selected_candidate_id"] = candidate.candidate_id
    result["selected_feature_set"] = candidate.feature_set
    result["selected_hidden_layers"] = [
        list(candidate.hidden_layers) for _ in range(len(result))
    ]
    result["selected_dropout"] = candidate.dropout
    result["selected_learning_rate"] = candidate.learning_rate
    result["selected_parameter_count"] = parameter_count
    result["transformed_input_dimension"] = transformed_input_dimension
    return result.loc[:, SELECTED_OOF_PREDICTION_COLUMNS]


def _write_selected_fold_artifacts(
    *,
    output_directory: Path,
    fold: FoldSplit,
    candidate: ProtocolNeuralCandidate,
    parameter_count: int,
    transformed_input_dimension: int,
    candidate_seed: int,
    training: FoldTrainingResult,
    preprocessor: ProtocolPreprocessor,
    config: TrainingConfig,
    feature_names: Sequence[str],
) -> tuple[Path, Path, Path, Path, Path]:
    fold_directory = output_directory / f"fold_{fold.fold_number}"
    fold_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = fold_directory / "selected_model_checkpoint.pt"
    preprocessor_path = fold_directory / "fitted_preprocessor.joblib"
    metadata_path = fold_directory / "model_config_metadata.json"
    preprocessing_metadata_path = fold_directory / "preprocessing_metadata.json"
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
            "feature_set": candidate.feature_set,
            "hidden_layers": list(candidate.hidden_layers),
            "dropout": candidate.dropout,
            "learning_rate": candidate.learning_rate,
            "trainable_parameter_count": parameter_count,
            "transformed_input_dimension": transformed_input_dimension,
            "test_data_used_for_selection": False,
            "preprocessing_metadata": preprocessor.metadata(),
        }
    )
    torch.save(checkpoint, checkpoint_path)
    joblib.dump(preprocessor, preprocessor_path)

    preprocessing_metadata = preprocessor.metadata()
    preprocessing_metadata_path.write_text(
        json.dumps(preprocessing_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "candidate_id": candidate.candidate_id,
        "feature_set": candidate.feature_set,
        "hidden_layers": list(candidate.hidden_layers),
        "dropout": candidate.dropout,
        "learning_rate": candidate.learning_rate,
        "trainable_parameter_count": parameter_count,
        "transformed_input_dimension": transformed_input_dimension,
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
        "preprocessing": preprocessing_metadata,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    history = training.history.copy()
    history.insert(1, "candidate_id", candidate.candidate_id)
    history.insert(2, "feature_set", candidate.feature_set)
    history.insert(3, "random_seed", candidate_seed)
    history["hidden_layers"] = [
        list(candidate.hidden_layers) for _ in range(len(history))
    ]
    history["dropout"] = candidate.dropout
    history["learning_rate"] = candidate.learning_rate
    history["trainable_parameter_count"] = parameter_count
    history["transformed_input_dimension"] = transformed_input_dimension
    history.to_parquet(history_path, index=False)
    return (
        checkpoint_path,
        preprocessor_path,
        metadata_path,
        preprocessing_metadata_path,
        history_path,
    )


@dataclass
class ProtocolNeuralSearchResult:
    """Outputs from fold-local protocol-aware candidate selection."""

    folds: list[FoldSplit]
    candidate_results: pd.DataFrame
    fold_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame
    selected_checkpoint_paths: list[Path]
    selected_preprocessor_paths: list[Path]
    selected_metadata_paths: list[Path]
    selected_preprocessing_metadata_paths: list[Path]
    selected_history_paths: list[Path]


@dataclass(frozen=True)
class ProtocolSearchHooks:
    """Optional fold-local customizations for the generic protocol search.

    Defaults retain the original protocol-aware architecture and artifacts.
    Hooks receive only the current fold's training-derived initialization; the
    outer test frame is unavailable until after candidate selection.
    """

    model_factory: Callable[
        [ProtocolNeuralCandidate, int, int, object], nn.Module
    ] | None = None
    fold_local_model_initialization: Callable[
        [FoldSplit, pd.DataFrame, TrainingConfig], object
    ] | None = None
    prediction_enrichment: Callable[
        [pd.DataFrame, nn.Module, pd.DataFrame, Sequence[str]], pd.DataFrame
    ] | None = None
    metadata_enrichment: Callable[
        [dict[str, object], nn.Module, FoldSplit, object], Mapping[str, object]
    ] | None = None


def _assert_targets_and_weights_unchanged(
    original: pd.DataFrame,
    prepared: pd.DataFrame,
) -> None:
    for column in (
        "event_observed",
        "remaining_observed_duration",
        "sample_weight",
    ):
        left = original[column].to_numpy()
        right = prepared[column].to_numpy()
        if not np.array_equal(left, right, equal_nan=True):
            raise RuntimeError(f"{column} changed during preprocessing")


def run_protocol_aware_search(
    dataset: pd.DataFrame,
    *,
    model_directory: Path,
    candidate_results_path: Path,
    fold_metrics_path: Path,
    oof_predictions_path: Path,
    config: TrainingConfig = TrainingConfig(),
    candidates: Sequence[ProtocolNeuralCandidate] = PROTOCOL_NEURAL_CANDIDATES,
    hooks: ProtocolSearchHooks = ProtocolSearchHooks(),
) -> ProtocolNeuralSearchResult:
    """Run the fixed four-candidate search without test-fold leakage."""
    validate_protocol_dataset(dataset)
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
        candidate_results_path,
        fold_metrics_path,
        oof_predictions_path,
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    candidate_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    checkpoint_paths: list[Path] = []
    preprocessor_paths: list[Path] = []
    metadata_paths: list[Path] = []
    preprocessing_metadata_paths: list[Path] = []
    history_paths: list[Path] = []

    def default_model_factory(
        candidate: ProtocolNeuralCandidate,
        number_of_features: int,
        number_of_intervals: int,
        initialization: object,
    ) -> nn.Module:
        del initialization
        return _candidate_model(
            candidate,
            number_of_features=number_of_features,
            number_of_intervals=number_of_intervals,
        )

    model_factory = hooks.model_factory or default_model_factory
    fold_initializer = hooks.fold_local_model_initialization or (
        lambda fold, train_rows, current_config: None
    )

    for fold in folds:
        train_rows = _rows_for_batteries(dataset, fold.train_battery_ids)
        validation_rows = _rows_for_batteries(
            dataset, fold.validation_battery_ids
        )
        fold_initialization = fold_initializer(fold, train_rows.copy(), config)
        preprocessors = {
            feature_set: fit_protocol_preprocessor(
                dataset,
                fold.train_battery_ids,
                feature_set=feature_set,
            )
            for feature_set in FEATURE_SET_NAMES
        }
        prepared = {
            feature_set: (
                preprocessors[feature_set].prepare(train_rows),
                preprocessors[feature_set].prepare(validation_rows),
            )
            for feature_set in FEATURE_SET_NAMES
        }
        for original, pair in zip(
            (train_rows, validation_rows),
            zip(*prepared.values(), strict=True),
            strict=True,
        ):
            # This check is deliberately about the untransformed target data;
            # it makes accidental mutation visible during future refactors.
            for prepared_frame in pair:
                _assert_targets_and_weights_unchanged(original, prepared_frame)

        fold_trainings: dict[str, FoldTrainingResult] = {}
        fold_preprocessors: dict[str, ProtocolPreprocessor] = {}
        fold_feature_names: dict[str, list[str]] = {}
        fold_parameter_counts: dict[str, int] = {}
        search_indices: list[int] = []

        for candidate in candidate_values:
            preprocessor = preprocessors[candidate.feature_set]
            train_prepared, validation_prepared = prepared[candidate.feature_set]
            feature_names = list(preprocessor.transformed_feature_order)
            input_dimension = len(feature_names)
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
            parameter_count = model_parameter_count(
                model_factory(
                    candidate,
                    input_dimension,
                    config.number_of_intervals,
                    fold_initialization,
                )
            )
            training = train_one_fold(
                train_prepared,
                validation_prepared,
                _TransformedFeatureIdentity(),
                fold_number=fold.fold_number,
                config=candidate_config,
                feature_names=feature_names,
                model_factory=lambda candidate=candidate: model_factory(
                    candidate,
                    input_dimension,
                    config.number_of_intervals,
                    fold_initialization,
                ),
            )
            fold_trainings[candidate.candidate_id] = training
            fold_preprocessors[candidate.candidate_id] = preprocessor
            fold_feature_names[candidate.candidate_id] = feature_names
            fold_parameter_counts[candidate.candidate_id] = parameter_count
            search_indices.append(len(candidate_rows))
            candidate_rows.append(
                {
                    "fold_number": fold.fold_number,
                    "candidate_id": candidate.candidate_id,
                    "feature_set": candidate.feature_set,
                    "random_seed": candidate_seed,
                    "hidden_layers": list(candidate.hidden_layers),
                    "dropout": candidate.dropout,
                    "learning_rate": candidate.learning_rate,
                    "trainable_parameter_count": parameter_count,
                    "transformed_input_dimension": input_dimension,
                    "best_epoch": training.best_epoch,
                    "best_validation_nll": training.best_validation_loss,
                    "selected_for_fold": False,
                }
            )

        fold_search = pd.DataFrame([candidate_rows[i] for i in search_indices])
        selected_id = select_candidate_id(fold_search)
        for index in search_indices:
            candidate_rows[index]["selected_for_fold"] = (
                candidate_rows[index]["candidate_id"] == selected_id
            )
        selected_candidate = next(
            candidate
            for candidate in candidate_values
            if candidate.candidate_id == selected_id
        )
        selected_training = fold_trainings[selected_id]
        selected_preprocessor = fold_preprocessors[selected_id]
        selected_feature_names = fold_feature_names[selected_id]
        selected_parameter_count = fold_parameter_counts[selected_id]
        selected_input_dimension = len(selected_feature_names)
        selected_seed = candidate_random_seed(
            config.random_seed, fold.fold_number, selected_id
        )

        # The test rows are touched only after validation-only selection.
        test_rows = _rows_for_batteries(dataset, fold.test_battery_ids)
        test_prepared = selected_preprocessor.prepare(test_rows)
        _assert_targets_and_weights_unchanged(test_rows, test_prepared)
        selected_config = replace(
            config,
            learning_rate=selected_candidate.learning_rate,
            random_seed=selected_seed,
        )
        predictions, test_nll = _predict_test_rows(
            selected_training.model,
            test_prepared,
            _TransformedFeatureIdentity(),
            fold_number=fold.fold_number,
            config=selected_config,
            feature_names=selected_feature_names,
        )
        predictions = _selected_prediction_metadata(
            predictions,
            selected_candidate,
            selected_parameter_count,
            selected_input_dimension,
        )
        if hooks.prediction_enrichment is not None:
            predictions = hooks.prediction_enrichment(
                predictions,
                selected_training.model,
                test_prepared,
                selected_feature_names,
            )
        prediction_frames.append(predictions)
        metric_rows.append(
            {
                "fold_number": fold.fold_number,
                "metric_scope": EXPLORATORY_METRIC_SCOPE,
                "selected_candidate_id": selected_id,
                "selected_feature_set": selected_candidate.feature_set,
                "selected_hidden_layers": list(selected_candidate.hidden_layers),
                "selected_dropout": selected_candidate.dropout,
                "selected_learning_rate": selected_candidate.learning_rate,
                "selected_parameter_count": selected_parameter_count,
                "transformed_input_dimension": selected_input_dimension,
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
                "best_validation_nll": selected_training.best_validation_loss,
                "train_battery_count": len(fold.train_battery_ids),
                "validation_battery_count": len(fold.validation_battery_ids),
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
            transformed_input_dimension=selected_input_dimension,
            candidate_seed=selected_seed,
            training=selected_training,
            preprocessor=selected_preprocessor,
            config=config,
            feature_names=selected_feature_names,
        )
        if hooks.metadata_enrichment is not None:
            metadata_path = paths[2]
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            additions = hooks.metadata_enrichment(
                metadata,
                selected_training.model,
                fold,
                fold_initialization,
            )
            metadata.update(dict(additions))
            metadata_path.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        checkpoint_paths.append(paths[0])
        preprocessor_paths.append(paths[1])
        metadata_paths.append(paths[2])
        preprocessing_metadata_paths.append(paths[3])
        history_paths.append(paths[4])

    candidate_results = pd.DataFrame(
        candidate_rows, columns=CANDIDATE_RESULT_COLUMNS
    )
    fold_metrics = pd.DataFrame(metric_rows, columns=SELECTED_FOLD_METRIC_COLUMNS)
    oof_predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        .sort_values(["battery_id", "prediction_cycle"])
        .reset_index(drop=True)
    )
    validate_selected_oof_predictions(dataset, oof_predictions)
    expected = dataset.sort_values(["battery_id", "prediction_cycle"]).reset_index(
        drop=True
    )
    observed = oof_predictions.sort_values(
        ["battery_id", "prediction_cycle"]
    ).reset_index(drop=True)
    for column in ("event_observed", "remaining_observed_duration"):
        if not np.array_equal(
            expected[column].to_numpy(),
            observed[column].to_numpy(),
            equal_nan=True,
        ):
            raise RuntimeError(f"OOF {column} values changed")

    candidate_results.to_parquet(candidate_results_path, index=False)
    fold_metrics.to_parquet(fold_metrics_path, index=False)
    oof_predictions.to_parquet(oof_predictions_path, index=False)
    return ProtocolNeuralSearchResult(
        folds=folds,
        candidate_results=candidate_results,
        fold_metrics=fold_metrics,
        oof_predictions=oof_predictions,
        selected_checkpoint_paths=checkpoint_paths,
        selected_preprocessor_paths=preprocessor_paths,
        selected_metadata_paths=metadata_paths,
        selected_preprocessing_metadata_paths=preprocessing_metadata_paths,
        selected_history_paths=history_paths,
    )


def protocol_candidate_summary(
    candidate_results: pd.DataFrame,
) -> pd.DataFrame:
    """Return the selected-candidate frequency in fixed candidate order."""
    counts = (
        candidate_results.loc[candidate_results["selected_for_fold"]]
        .groupby("candidate_id")
        .size()
    )
    return pd.DataFrame(
        {
            "candidate_id": [candidate.candidate_id for candidate in CANDIDATES],
            "folds_selected": [
                int(counts.get(candidate.candidate_id, 0))
                for candidate in CANDIDATES
            ],
        }
    )
