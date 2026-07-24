"""Leakage-safe OOF comparison of simple and selected neural survival models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS
from pipeline.ml.discrete_time_survival import (
    INTERVAL_WIDTH,
    MAXIMUM_HORIZON,
    NUMBER_OF_INTERVALS,
    DiscreteTimeSurvivalMLP,
    event_probability_by_horizon,
    expected_rul_from_survival,
    hazards_to_survival,
    logits_to_survival,
    median_rul_from_survival,
)
from pipeline.ml.evaluate_neural_survival import horizon_targets
from pipeline.ml.train_neural_survival import (
    EXPLORATORY_METRIC_SCOPE,
    PREDICTION_HORIZONS,
    FoldSplit,
    TrainingConfig,
    _fold_tensors,
    _predict_test_rows,
    _rows_for_batteries,
    fit_fold_scaler,
    make_grouped_folds,
    train_one_fold,
    validate_training_dataset,
)


NONPARAMETRIC_MODEL = "nonparametric_discrete_hazard"
LINEAR_MODEL = "linear_discrete_hazard"
NEURAL_MODEL = "selected_neural_survival"
MODEL_NAMES = (NONPARAMETRIC_MODEL, LINEAR_MODEL, NEURAL_MODEL)
KEY_COLUMNS = ("battery_id", "prediction_cycle")
EVALUATION_GROUPS = ("all_batteries", "excluding_software_crash")
PROBABILITY_EPSILON = 1e-7

PREDICTION_COLUMNS = (
    "model",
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


@dataclass
class BaselineComparisonResult:
    """In-memory outputs from fitting and comparing all OOF models."""

    folds: list[FoldSplit]
    oof_predictions: pd.DataFrame
    baseline_fold_metrics: pd.DataFrame
    model_comparison: pd.DataFrame


def estimate_weighted_interval_hazards(
    durations: Sequence[int] | np.ndarray,
    event_observed: Sequence[bool] | np.ndarray,
    sample_weight: Sequence[float] | np.ndarray,
    *,
    interval_width: int = INTERVAL_WIDTH,
    maximum_horizon: int = MAXIMUM_HORIZON,
    epsilon: float = PROBABILITY_EPSILON,
) -> np.ndarray:
    """Estimate conditional hazards from weighted event and risk-set counts.

    An event row is at risk through its event interval. A censored row is at
    risk through its censoring interval but never contributes to event counts.
    """
    duration = np.asarray(durations, dtype=float)
    event = np.asarray(event_observed, dtype=bool)
    weight = np.asarray(sample_weight, dtype=float)
    if duration.ndim != 1 or event.shape != duration.shape or weight.shape != duration.shape:
        raise ValueError("durations, events, and weights must be matching vectors")
    if (
        not np.isfinite(duration).all()
        or not np.equal(duration, np.floor(duration)).all()
        or (duration <= 0).any()
        or (duration > maximum_horizon).any()
    ):
        raise ValueError("durations must be whole cycles inside the horizon")
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("sample weights must be finite and nonnegative")
    if not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must be between zero and one half")

    interval_index = ((duration.astype(int) - 1) // interval_width)
    hazards = np.zeros(maximum_horizon // interval_width, dtype=float)
    for index in range(len(hazards)):
        risk_weight = weight[interval_index >= index].sum()
        event_weight = weight[event & (interval_index == index)].sum()
        raw_hazard = event_weight / risk_weight if risk_weight > 0 else 0.0
        hazards[index] = np.clip(raw_hazard, epsilon, 1.0 - epsilon)
    return hazards


def survival_from_hazards(hazards: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return the bounded, non-increasing interval-end survival curve."""
    values = np.asarray(hazards, dtype=float)
    if values.shape != (NUMBER_OF_INTERVALS,):
        raise ValueError(f"hazards must have shape ({NUMBER_OF_INTERVALS},)")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("hazards must be finite probabilities")
    return np.cumprod(1.0 - values)


def _numpy_weighted_nll(
    hazards: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    weights: np.ndarray,
) -> float:
    interval_index = (durations.astype(int) - 1) // INTERVAL_WIDTH
    clipped = np.clip(hazards, PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)
    losses = np.zeros(len(durations), dtype=float)
    for row, (index, event) in enumerate(zip(interval_index, events, strict=True)):
        survive_through = index if event else index + 1
        losses[row] = -np.log1p(-clipped[:survive_through]).sum()
        if event:
            losses[row] -= np.log(clipped[index])
    return float(np.average(losses, weights=weights))


def _prediction_frame_from_survival(
    rows: pd.DataFrame,
    survival: np.ndarray,
    *,
    model: str,
    fold_number: int,
) -> pd.DataFrame:
    survival_tensor = torch.as_tensor(survival, dtype=torch.float32)
    if survival_tensor.ndim == 1:
        survival_tensor = survival_tensor.repeat(len(rows), 1)
    median = median_rul_from_survival(survival_tensor).numpy()
    expected = expected_rul_from_survival(survival_tensor).numpy()
    probabilities = {
        horizon: event_probability_by_horizon(survival_tensor, horizon).numpy()
        for horizon in PREDICTION_HORIZONS
    }
    return pd.DataFrame(
        {
            "model": model,
            "battery_id": rows["battery_id"].astype(str).to_numpy(),
            "prediction_cycle": rows["prediction_cycle"].to_numpy(dtype=np.int64),
            "fold_number": fold_number,
            "event_observed": rows["event_observed"].to_numpy(dtype=bool),
            "remaining_observed_duration": rows[
                "remaining_observed_duration"
            ].to_numpy(dtype=np.int64),
            "predicted_median_rul": median,
            "predicted_restricted_expected_rul": expected,
            **{
                f"event_probability_{horizon}": probability
                for horizon, probability in probabilities.items()
            },
        },
        columns=PREDICTION_COLUMNS,
    )


def fit_nonparametric_fold(
    train_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
    *,
    fold_number: int,
) -> tuple[pd.DataFrame, float, np.ndarray]:
    """Fit the weighted training-only hazard and predict the test landmarks."""
    hazards = estimate_weighted_interval_hazards(
        train_rows["remaining_observed_duration"],
        train_rows["event_observed"],
        train_rows["sample_weight"],
    )
    survival = survival_from_hazards(hazards)
    predictions = _prediction_frame_from_survival(
        test_rows, survival, model=NONPARAMETRIC_MODEL, fold_number=fold_number
    )
    test_nll = _numpy_weighted_nll(
        hazards,
        test_rows["remaining_observed_duration"].to_numpy(dtype=int),
        test_rows["event_observed"].to_numpy(dtype=bool),
        test_rows["sample_weight"].to_numpy(dtype=float),
    )
    return predictions, test_nll, hazards


def fit_linear_fold(
    dataset: pd.DataFrame,
    fold: FoldSplit,
    *,
    config: TrainingConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit a feature-linear hazard model with train-only scaling and val stopping."""
    train_rows = _rows_for_batteries(dataset, fold.train_battery_ids)
    validation_rows = _rows_for_batteries(dataset, fold.validation_battery_ids)
    test_rows = _rows_for_batteries(dataset, fold.test_battery_ids)
    scaler = fit_fold_scaler(dataset, fold.train_battery_ids)
    training = train_one_fold(
        train_rows,
        validation_rows,
        scaler,
        fold_number=fold.fold_number,
        config=config,
        model_factory=lambda: DiscreteTimeSurvivalMLP(
            number_of_features=len(FEATURE_COLUMNS),
            number_of_intervals=NUMBER_OF_INTERVALS,
            hidden_layers=(),
            dropout=0.0,
        ),
    )
    raw_predictions, test_nll = _predict_test_rows(
        training.model,
        test_rows,
        scaler,
        fold_number=fold.fold_number,
        config=config,
        feature_names=FEATURE_COLUMNS,
    )
    predictions = raw_predictions.assign(model=LINEAR_MODEL).loc[
        :, PREDICTION_COLUMNS
    ]
    return predictions, {
        "weighted_test_nll": test_nll,
        "best_epoch": training.best_epoch,
        "best_validation_nll": training.best_validation_loss,
    }


def expected_fold_assignment(folds: Sequence[FoldSplit]) -> dict[str, int]:
    """Map every OOF battery to its exact make_grouped_folds test fold."""
    assignment: dict[str, int] = {}
    for fold in folds:
        for battery_id in fold.test_battery_ids:
            if battery_id in assignment:
                raise ValueError(f"battery {battery_id} occurs in multiple test folds")
            assignment[str(battery_id)] = int(fold.fold_number)
    return assignment


def verify_neural_fold_assignments(
    neural_predictions: pd.DataFrame,
    folds: Sequence[FoldSplit],
) -> None:
    """Fail unless every neural OOF battery has the exact expected fold."""
    assignment = expected_fold_assignment(folds)
    observed = neural_predictions.groupby("battery_id")["fold_number"].nunique()
    if (observed != 1).any():
        raise ValueError("neural OOF fold_number is not constant within battery")
    actual = (
        neural_predictions.groupby("battery_id")["fold_number"].first().astype(int).to_dict()
    )
    if actual != assignment:
        mismatches = sorted(
            battery_id
            for battery_id in set(actual) | set(assignment)
            if actual.get(battery_id) != assignment.get(battery_id)
        )
        raise ValueError(
            "neural OOF batteries do not reuse expected grouped folds: "
            + ", ".join(mismatches[:8])
        )


def validate_identical_oof_keys(
    landmarks: pd.DataFrame,
    predictions_by_model: dict[str, pd.DataFrame],
) -> None:
    """Fail on missing, duplicate, extra, or mismatched model OOF keys."""
    landmark_keys = landmarks.loc[:, KEY_COLUMNS].copy()
    if landmark_keys.duplicated().any():
        raise ValueError("landmark dataset contains duplicate OOF keys")
    expected = set(map(tuple, landmark_keys.astype({"battery_id": str}).to_numpy()))
    for model in MODEL_NAMES:
        if model not in predictions_by_model:
            raise ValueError(f"missing OOF predictions for {model}")
        frame = predictions_by_model[model]
        if frame.duplicated(list(KEY_COLUMNS)).any():
            raise ValueError(f"{model} contains duplicate OOF keys")
        actual = set(
            map(
                tuple,
                frame.loc[:, KEY_COLUMNS].astype({"battery_id": str}).to_numpy(),
            )
        )
        if actual != expected or len(frame) != len(landmarks):
            raise ValueError(f"{model} OOF keys do not exactly match landmarks")


def _weighted_average(values: pd.Series, weights: pd.Series) -> float:
    return float(np.average(values.to_numpy(dtype=float), weights=weights.to_numpy(dtype=float)))


def calculate_fold_metrics(
    predictions: pd.DataFrame,
    landmarks: pd.DataFrame,
    *,
    model: str,
    fold_number: int,
    evaluation_group: str,
    weighted_test_nll: float | None = None,
) -> list[dict[str, object]]:
    """Calculate event-only RUL and known-status Brier metrics for one fold."""
    keys = list(KEY_COLUMNS)
    targets = landmarks.loc[:, [*keys, "termination_type", "sample_weight"]]
    joined = predictions.merge(targets, on=keys, validate="one_to_one")
    if evaluation_group == "excluding_software_crash":
        joined = joined.loc[~joined["termination_type"].eq("software_crash")]
    elif evaluation_group != "all_batteries":
        raise ValueError(f"unknown evaluation group {evaluation_group}")

    event = joined.loc[joined["event_observed"].astype(bool)].copy()
    metrics: list[tuple[str, int | None, float]] = []
    for prediction_name, label in (
        ("predicted_restricted_expected_rul", "event_landmark_expected_rul"),
        ("predicted_median_rul", "event_landmark_median_rul"),
    ):
        error = event[prediction_name].astype(float) - event[
            "remaining_observed_duration"
        ].astype(float)
        metrics.extend(
            [
                (f"{label}_mae", None, _weighted_average(error.abs(), event["sample_weight"])),
                (f"{label}_bias", None, _weighted_average(error, event["sample_weight"])),
            ]
        )
    if weighted_test_nll is not None:
        metrics.append(("weighted_test_nll", None, float(weighted_test_nll)))
    for horizon in PREDICTION_HORIZONS:
        target = horizon_targets(joined, horizon)
        known = target.notna()
        probability = joined.loc[known, f"event_probability_{horizon}"].to_numpy(dtype=float)
        weight = joined.loc[known, "sample_weight"].to_numpy(dtype=float)
        brier = float(
            np.average(
                np.square(probability - target.loc[known].to_numpy(dtype=float)),
                weights=weight,
            )
        )
        metrics.append(("known_status_brier_score", horizon, brier))
    return [
        {
            "model": model,
            "evaluation_group": evaluation_group,
            "statistic": "fold",
            "fold_number": fold_number,
            "metric": metric,
            "horizon_cycles": horizon,
            "value": value,
            "metric_scope": EXPLORATORY_METRIC_SCOPE,
        }
        for metric, horizon, value in metrics
    ]


def aggregate_comparison(fold_rows: pd.DataFrame) -> pd.DataFrame:
    """Append fold mean and sample standard deviation to tidy fold metrics."""
    group_columns = ["model", "evaluation_group", "metric", "horizon_cycles"]
    aggregates: list[pd.DataFrame] = []
    for statistic, function in (("fold_mean", "mean"), ("fold_sample_sd", "std")):
        summary = (
            fold_rows.groupby(group_columns, dropna=False, as_index=False)["value"]
            .agg(function)
            .assign(
                statistic=statistic,
                fold_number=pd.Series(pd.NA, dtype="Int64"),
                metric_scope=EXPLORATORY_METRIC_SCOPE,
            )
        )
        aggregates.append(summary)
    return pd.concat([fold_rows, *aggregates], ignore_index=True).sort_values(
        ["evaluation_group", "metric", "horizon_cycles", "statistic", "model", "fold_number"],
        na_position="last",
    ).reset_index(drop=True)


def run_baseline_comparison(
    landmarks: pd.DataFrame,
    neural_predictions: pd.DataFrame,
    neural_fold_metrics: pd.DataFrame,
    *,
    linear_config: TrainingConfig = TrainingConfig(),
) -> BaselineComparisonResult:
    """Fit both baselines and compare their exact OOF keys to saved neural OOF."""
    validate_training_dataset(landmarks)
    folds = make_grouped_folds(
        landmarks,
        number_of_folds=linear_config.number_of_folds,
        validation_fraction=linear_config.validation_fraction,
        random_seed=linear_config.random_seed,
    )
    verify_neural_fold_assignments(neural_predictions, folds)

    prediction_frames: list[pd.DataFrame] = []
    baseline_metric_rows: list[dict[str, object]] = []
    nll_by_model_fold: dict[tuple[str, int], float] = {}
    for fold in folds:
        train_rows = _rows_for_batteries(landmarks, fold.train_battery_ids)
        test_rows = _rows_for_batteries(landmarks, fold.test_battery_ids)
        nonparametric, nonparametric_nll, hazards = fit_nonparametric_fold(
            train_rows, test_rows, fold_number=fold.fold_number
        )
        linear, linear_details = fit_linear_fold(
            landmarks, fold, config=linear_config
        )
        prediction_frames.extend([nonparametric, linear])
        for model, nll, best_epoch, best_validation in (
            (NONPARAMETRIC_MODEL, nonparametric_nll, pd.NA, np.nan),
            (
                LINEAR_MODEL,
                float(linear_details["weighted_test_nll"]),
                int(linear_details["best_epoch"]),
                float(linear_details["best_validation_nll"]),
            ),
        ):
            nll_by_model_fold[(model, fold.fold_number)] = nll
            baseline_metric_rows.append(
                {
                    "model": model,
                    "fold_number": fold.fold_number,
                    "weighted_test_nll": nll,
                    "best_epoch": best_epoch,
                    "best_validation_nll": best_validation,
                    "train_battery_count": len(fold.train_battery_ids),
                    "validation_battery_count": len(fold.validation_battery_ids),
                    "test_battery_count": len(fold.test_battery_ids),
                    "minimum_fitted_hazard": float(hazards.min())
                    if model == NONPARAMETRIC_MODEL
                    else np.nan,
                    "maximum_fitted_hazard": float(hazards.max())
                    if model == NONPARAMETRIC_MODEL
                    else np.nan,
                    "metric_scope": EXPLORATORY_METRIC_SCOPE,
                }
            )

    baseline_predictions = pd.concat(prediction_frames, ignore_index=True)
    neural = neural_predictions.assign(model=NEURAL_MODEL).loc[:, PREDICTION_COLUMNS]
    by_model = {
        NONPARAMETRIC_MODEL: baseline_predictions.loc[
            baseline_predictions["model"].eq(NONPARAMETRIC_MODEL)
        ],
        LINEAR_MODEL: baseline_predictions.loc[
            baseline_predictions["model"].eq(LINEAR_MODEL)
        ],
        NEURAL_MODEL: neural,
    }
    validate_identical_oof_keys(landmarks, by_model)
    neural_nll = neural_fold_metrics.set_index("fold_number")["weighted_test_nll"]

    comparison_rows: list[dict[str, object]] = []
    for model, predictions in by_model.items():
        for fold in folds:
            fold_predictions = predictions.loc[
                predictions["fold_number"].eq(fold.fold_number)
            ]
            for group in EVALUATION_GROUPS:
                # Exact saved neural NLL and fitted baseline NLL are available
                # for the complete test fold only. The five saved neural
                # horizons cannot reconstruct a 20-interval subset NLL.
                nll = None
                if group == "all_batteries":
                    nll = (
                        float(neural_nll.loc[fold.fold_number])
                        if model == NEURAL_MODEL
                        else nll_by_model_fold[(model, fold.fold_number)]
                    )
                comparison_rows.extend(
                    calculate_fold_metrics(
                        fold_predictions,
                        landmarks,
                        model=model,
                        fold_number=fold.fold_number,
                        evaluation_group=group,
                        weighted_test_nll=nll,
                    )
                )

    comparison = aggregate_comparison(pd.DataFrame(comparison_rows))
    predictions = pd.concat([baseline_predictions, neural], ignore_index=True).sort_values(
        ["model", "battery_id", "prediction_cycle"]
    ).reset_index(drop=True)
    return BaselineComparisonResult(
        folds=folds,
        oof_predictions=predictions,
        baseline_fold_metrics=pd.DataFrame(baseline_metric_rows),
        model_comparison=comparison,
    )
