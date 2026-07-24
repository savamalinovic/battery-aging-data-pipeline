"""Evaluation helpers for grouped out-of-fold neural survival predictions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


JOIN_COLUMNS = ("battery_id", "prediction_cycle")
HORIZONS = (10, 20, 50, 100, 200)
EVALUATION_GROUPS = (
    "all_batteries",
    "excluding_software_crash",
)
EXPLORATORY_METRIC_SCOPE = "exploratory"
HORIZON_EVALUATION_METHOD = "known_status_complete_case"
PROBABILITY_CLIP_EPSILON = 1e-15

LANDMARK_EVALUATION_COLUMNS = (
    "battery_id",
    "prediction_cycle",
    "fold_number",
    "termination_type",
    "event_observed",
    "remaining_observed_duration",
    "sample_weight",
    "predicted_median_rul",
    "predicted_restricted_expected_rul",
    "event_probability_10",
    "event_probability_20",
    "event_probability_50",
    "event_probability_100",
    "event_probability_200",
    "actual_event_cycle",
    "predicted_eol_cycle_expected",
    "predicted_eol_cycle_median",
    "expected_rul_error",
    "median_rul_error",
    "expected_rul_absolute_error",
    "median_rul_absolute_error",
    "expected_rul_decreased_from_previous",
    "median_rul_decreased_from_previous",
)

BATTERY_METRIC_COLUMNS = (
    "battery_id",
    "fold_number",
    "termination_type",
    "event_observed",
    "expected_rul_mae",
    "median_rul_mae",
    "expected_rul_bias",
    "median_rul_bias",
    "predicted_eol_expected_std",
    "predicted_eol_expected_range",
    "predicted_eol_median_std",
    "predicted_eol_median_range",
    "expected_rul_decrease_fraction",
    "median_rul_decrease_fraction",
    "rul_decrease_fraction",
    "trajectory_consistency_fraction",
    "landmark_count",
    "metric_scope",
)

HORIZON_METRIC_COLUMNS = (
    "evaluation_group",
    "evaluation_method",
    "horizon_cycles",
    "known_row_count",
    "known_battery_count",
    "positive_event_count",
    "weighted_brier_score",
    "weighted_binary_log_loss",
    "weighted_roc_auc",
    "metric_scope",
)

REQUIRED_LANDMARK_COLUMNS = {
    *JOIN_COLUMNS,
    "event_observed",
    "remaining_observed_duration",
    "sample_weight",
    "termination_type",
}

REQUIRED_PREDICTION_COLUMNS = {
    *JOIN_COLUMNS,
    "fold_number",
    "event_observed",
    "remaining_observed_duration",
    "predicted_median_rul",
    "predicted_restricted_expected_rul",
    *(f"event_probability_{horizon}" for horizon in HORIZONS),
}


def _require_columns(
    frame: pd.DataFrame,
    required: set[str],
    source_name: str,
) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: "
            + ", ".join(missing)
        )


def _reject_duplicate_keys(
    frame: pd.DataFrame,
    source_name: str,
) -> None:
    duplicates = frame.duplicated(list(JOIN_COLUMNS), keep=False)
    if duplicates.any():
        examples = (
            frame.loc[duplicates, list(JOIN_COLUMNS)]
            .drop_duplicates()
            .head(5)
            .astype(str)
            .agg("/".join, axis=1)
            .tolist()
        )
        raise ValueError(
            f"{source_name} contains duplicate battery_id/prediction_cycle "
            "rows: " + ", ".join(examples)
        )


def _validate_numeric_predictions(frame: pd.DataFrame) -> None:
    numeric_columns = [
        "predicted_median_rul",
        "predicted_restricted_expected_rul",
        *(f"event_probability_{horizon}" for horizon in HORIZONS),
    ]
    numeric = frame.loc[:, numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("OOF predictions contain NaN or infinite values")
    probability_columns = [
        f"event_probability_{horizon}" for horizon in HORIZONS
    ]
    if (
        (numeric.loc[:, probability_columns] < 0).any().any()
        or (numeric.loc[:, probability_columns] > 1).any().any()
    ):
        raise ValueError("OOF event probabilities must be between zero and one")


def join_oof_predictions(
    landmarks: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Join every target and OOF prediction exactly once on the required keys."""
    _require_columns(
        landmarks, REQUIRED_LANDMARK_COLUMNS, "landmark targets"
    )
    _require_columns(
        predictions, REQUIRED_PREDICTION_COLUMNS, "OOF predictions"
    )
    _reject_duplicate_keys(landmarks, "landmark targets")
    _reject_duplicate_keys(predictions, "OOF predictions")
    _validate_numeric_predictions(predictions)

    landmark_columns = [
        *JOIN_COLUMNS,
        "termination_type",
        "event_observed",
        "remaining_observed_duration",
        "sample_weight",
    ]
    prediction_columns = [
        *JOIN_COLUMNS,
        "fold_number",
        "event_observed",
        "remaining_observed_duration",
        "predicted_median_rul",
        "predicted_restricted_expected_rul",
        *(f"event_probability_{horizon}" for horizon in HORIZONS),
    ]
    try:
        joined = landmarks.loc[:, landmark_columns].merge(
            predictions.loc[:, prediction_columns],
            on=list(JOIN_COLUMNS),
            how="outer",
            validate="one_to_one",
            indicator=True,
            suffixes=("_target", "_prediction"),
            sort=True,
        )
    except pd.errors.MergeError as exc:
        raise ValueError(
            "landmark targets and OOF predictions must join one-to-one"
        ) from exc

    unmatched = joined["_merge"].ne("both")
    if unmatched.any():
        counts = joined.loc[unmatched, "_merge"].value_counts()
        missing_predictions = int(counts.get("left_only", 0))
        missing_targets = int(counts.get("right_only", 0))
        raise ValueError(
            "OOF join is incomplete: "
            f"{missing_predictions} target rows lack predictions and "
            f"{missing_targets} prediction rows lack targets"
        )
    joined = joined.drop(columns="_merge")

    target_events = joined["event_observed_target"].astype(bool)
    prediction_events = joined["event_observed_prediction"].astype(bool)
    if not target_events.equals(prediction_events):
        raise ValueError(
            "OOF event_observed values conflict with landmark targets"
        )
    target_durations = pd.to_numeric(
        joined["remaining_observed_duration_target"], errors="coerce"
    )
    prediction_durations = pd.to_numeric(
        joined["remaining_observed_duration_prediction"], errors="coerce"
    )
    if not np.array_equal(
        target_durations.to_numpy(),
        prediction_durations.to_numpy(),
        equal_nan=True,
    ):
        raise ValueError(
            "OOF remaining durations conflict with landmark targets"
        )

    joined["event_observed"] = target_events
    joined["remaining_observed_duration"] = target_durations
    joined = joined.drop(
        columns=[
            "event_observed_target",
            "event_observed_prediction",
            "remaining_observed_duration_target",
            "remaining_observed_duration_prediction",
        ]
    )
    return add_landmark_evaluation_columns(joined)


def add_landmark_evaluation_columns(joined: pd.DataFrame) -> pd.DataFrame:
    """Add predicted EOL, event-only actual/errors, and RUL transitions."""
    result = joined.copy()
    event_mask = result["event_observed"].astype(bool)
    prediction_cycle = pd.to_numeric(
        result["prediction_cycle"], errors="raise"
    ).astype(float)
    duration = pd.to_numeric(
        result["remaining_observed_duration"], errors="raise"
    ).astype(float)
    expected_rul = pd.to_numeric(
        result["predicted_restricted_expected_rul"], errors="raise"
    ).astype(float)
    median_rul = pd.to_numeric(
        result["predicted_median_rul"], errors="raise"
    ).astype(float)

    result["actual_event_cycle"] = np.where(
        event_mask, prediction_cycle + duration, np.nan
    )
    result["predicted_eol_cycle_expected"] = (
        prediction_cycle + expected_rul
    )
    result["predicted_eol_cycle_median"] = prediction_cycle + median_rul
    result["expected_rul_error"] = np.where(
        event_mask, expected_rul - duration, np.nan
    )
    result["median_rul_error"] = np.where(
        event_mask, median_rul - duration, np.nan
    )
    result["expected_rul_absolute_error"] = np.abs(
        result["expected_rul_error"]
    )
    result["median_rul_absolute_error"] = np.abs(
        result["median_rul_error"]
    )
    result = result.sort_values(
        ["battery_id", "prediction_cycle"]
    ).reset_index(drop=True)
    result["expected_rul_decreased_from_previous"] = pd.Series(
        pd.NA, index=result.index, dtype="boolean"
    )
    result["median_rul_decreased_from_previous"] = pd.Series(
        pd.NA, index=result.index, dtype="boolean"
    )
    for _, indices in result.groupby("battery_id", sort=False).groups.items():
        ordered_indices = list(indices)
        if len(ordered_indices) < 2:
            continue
        expected_decreased = (
            result.loc[
                ordered_indices, "predicted_restricted_expected_rul"
            ]
            .astype(float)
            .diff()
            .lt(0)
        )
        median_decreased = (
            result.loc[ordered_indices, "predicted_median_rul"]
            .astype(float)
            .diff()
            .lt(0)
        )
        result.loc[
            ordered_indices[1:], "expected_rul_decreased_from_previous"
        ] = expected_decreased.iloc[1:].to_numpy(dtype=bool)
        result.loc[
            ordered_indices[1:], "median_rul_decreased_from_previous"
        ] = median_decreased.iloc[1:].to_numpy(dtype=bool)

    return result.loc[:, LANDMARK_EVALUATION_COLUMNS]


def _single_value(
    battery: pd.DataFrame,
    column: str,
) -> object:
    values = battery[column].drop_duplicates()
    if len(values) != 1:
        raise ValueError(
            f"{column} must be constant within battery "
            f"{battery['battery_id'].iloc[0]}"
        )
    return values.iloc[0]


def _weighted_average(
    values: pd.Series,
    weights: pd.Series,
) -> float:
    numeric_values = values.to_numpy(dtype=float)
    numeric_weights = weights.to_numpy(dtype=float)
    if not np.isfinite(numeric_weights).all() or (
        numeric_weights < 0
    ).any():
        raise ValueError("sample_weight must be finite and nonnegative")
    total_weight = numeric_weights.sum()
    if total_weight <= 0:
        raise ValueError("included sample weights must have a positive sum")
    return float(np.average(numeric_values, weights=numeric_weights))


def _boolean_fraction(values: pd.Series) -> float:
    observed = values.dropna()
    if observed.empty:
        return float("nan")
    return float(observed.astype(bool).mean())


def calculate_battery_metrics(
    trajectory: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate event accuracy, EOL stability, and RUL decreases by battery."""
    rows: list[dict[str, object]] = []
    for battery_id, battery in trajectory.groupby(
        "battery_id", sort=True
    ):
        battery = battery.sort_values("prediction_cycle")
        event_observed = bool(
            _single_value(battery, "event_observed")
        )
        weights = battery["sample_weight"]
        expected_decrease = _boolean_fraction(
            battery["expected_rul_decreased_from_previous"]
        )
        median_decrease = _boolean_fraction(
            battery["median_rul_decreased_from_previous"]
        )
        transition_values = pd.concat(
            [
                battery["expected_rul_decreased_from_previous"],
                battery["median_rul_decreased_from_previous"],
            ],
            ignore_index=True,
        )
        combined_consistency = _boolean_fraction(transition_values)
        expected_eol = battery[
            "predicted_eol_cycle_expected"
        ].to_numpy(dtype=float)
        median_eol = battery[
            "predicted_eol_cycle_median"
        ].to_numpy(dtype=float)
        eol_stability_metrics = {
            "predicted_eol_expected_std": float(
                np.std(expected_eol, ddof=0)
            ),
            "predicted_eol_expected_range": float(
                np.ptp(expected_eol)
            ),
            "predicted_eol_median_std": float(
                np.std(median_eol, ddof=0)
            ),
            "predicted_eol_median_range": float(
                np.ptp(median_eol)
            ),
        }

        if event_observed:
            event_metrics = {
                "expected_rul_mae": _weighted_average(
                    battery["expected_rul_absolute_error"], weights
                ),
                "median_rul_mae": _weighted_average(
                    battery["median_rul_absolute_error"], weights
                ),
                "expected_rul_bias": _weighted_average(
                    battery["expected_rul_error"], weights
                ),
                "median_rul_bias": _weighted_average(
                    battery["median_rul_error"], weights
                ),
            }
        else:
            event_metrics = {
                "expected_rul_mae": np.nan,
                "median_rul_mae": np.nan,
                "expected_rul_bias": np.nan,
                "median_rul_bias": np.nan,
            }
        rows.append(
            {
                "battery_id": str(battery_id),
                "fold_number": int(
                    _single_value(battery, "fold_number")
                ),
                "termination_type": str(
                    _single_value(battery, "termination_type")
                ),
                "event_observed": event_observed,
                **event_metrics,
                **eol_stability_metrics,
                "expected_rul_decrease_fraction": expected_decrease,
                "median_rul_decrease_fraction": median_decrease,
                "rul_decrease_fraction": combined_consistency,
                # Backward-compatible alias. This is only a RUL
                # monotonic-decrease diagnostic, not an EOL-stability measure.
                "trajectory_consistency_fraction": combined_consistency,
                "landmark_count": len(battery),
                "metric_scope": EXPLORATORY_METRIC_SCOPE,
            }
        )
    return pd.DataFrame(rows, columns=BATTERY_METRIC_COLUMNS)


def horizon_targets(
    trajectory: pd.DataFrame,
    horizon: int,
) -> pd.Series:
    """Return complete-case 1/0 status and NA for censoring by the horizon."""
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    event_observed = trajectory["event_observed"].astype(bool)
    duration = pd.to_numeric(
        trajectory["remaining_observed_duration"], errors="raise"
    )
    target = pd.Series(
        pd.NA, index=trajectory.index, dtype="Float64"
    )
    event_within_horizon = event_observed & duration.le(horizon)
    observed_beyond_horizon = duration.gt(horizon)
    target.loc[event_within_horizon] = 1.0
    target.loc[observed_beyond_horizon] = 0.0
    return target


def _weighted_binary_metrics(
    target: np.ndarray,
    probability: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, float]:
    if (
        not np.isfinite(target).all()
        or not np.isfinite(probability).all()
        or not np.isfinite(weights).all()
    ):
        raise ValueError("known horizon metric inputs must be finite")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(
            "known horizon sample weights must be nonnegative with "
            "positive total"
        )
    normalized_weights = weights / weights.sum()
    brier = float(
        np.sum(normalized_weights * np.square(probability - target))
    )
    clipped_probability = np.clip(
        probability,
        PROBABILITY_CLIP_EPSILON,
        1.0 - PROBABILITY_CLIP_EPSILON,
    )
    log_loss = float(
        -np.sum(
            normalized_weights
            * (
                target * np.log(clipped_probability)
                + (1.0 - target) * np.log(1.0 - clipped_probability)
            )
        )
    )
    if np.unique(target).size == 2:
        roc_auc = float(
            roc_auc_score(
                target, probability, sample_weight=weights
            )
        )
    else:
        roc_auc = float("nan")
    return brier, log_loss, roc_auc


def _evaluation_subset(
    trajectory: pd.DataFrame,
    evaluation_group: str,
) -> pd.DataFrame:
    if evaluation_group == "all_batteries":
        return trajectory
    if evaluation_group == "excluding_software_crash":
        return trajectory.loc[
            ~trajectory["termination_type"].eq("software_crash")
        ]
    raise ValueError(
        f"evaluation_group must be one of {EVALUATION_GROUPS}"
    )


def calculate_horizon_metrics(
    trajectory: pd.DataFrame,
    *,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """Calculate known-status complete-case exploratory horizon metrics.

    Rows censored at or before a horizon are excluded. These are not IPCW
    estimates and ``weighted_brier_score`` is not a standard
    censoring-adjusted survival Brier score.
    """
    rows: list[dict[str, object]] = []
    for evaluation_group in EVALUATION_GROUPS:
        subset = _evaluation_subset(trajectory, evaluation_group)
        for horizon in horizons:
            target = horizon_targets(subset, int(horizon))
            known = target.notna()
            known_rows = subset.loc[known]
            if known_rows.empty:
                brier = log_loss = roc_auc = float("nan")
            else:
                brier, log_loss, roc_auc = _weighted_binary_metrics(
                    target.loc[known].to_numpy(dtype=float),
                    known_rows[
                        f"event_probability_{horizon}"
                    ].to_numpy(dtype=float),
                    known_rows["sample_weight"].to_numpy(dtype=float),
                )
            rows.append(
                {
                    "evaluation_group": evaluation_group,
                    "evaluation_method": HORIZON_EVALUATION_METHOD,
                    "horizon_cycles": int(horizon),
                    "known_row_count": int(known.sum()),
                    "known_battery_count": int(
                        known_rows["battery_id"].nunique()
                    ),
                    "positive_event_count": int(
                        target.loc[known].sum()
                    ),
                    "weighted_brier_score": brier,
                    "weighted_binary_log_loss": log_loss,
                    "weighted_roc_auc": roc_auc,
                    "metric_scope": EXPLORATORY_METRIC_SCOPE,
                }
            )
    return pd.DataFrame(rows, columns=HORIZON_METRIC_COLUMNS)


def calculate_group_comparison(
    trajectory: pd.DataFrame,
    battery_metrics: pd.DataFrame,
    horizon_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize all-battery versus no-crash exploratory sensitivity."""
    rows: list[dict[str, object]] = []
    for evaluation_group in EVALUATION_GROUPS:
        subset = _evaluation_subset(trajectory, evaluation_group)
        subset_battery_ids = set(subset["battery_id"].astype(str))
        subset_batteries = battery_metrics.loc[
            battery_metrics["battery_id"].isin(subset_battery_ids)
        ]
        event_rows = subset.loc[subset["event_observed"].astype(bool)]
        event_batteries = subset_batteries.loc[
            subset_batteries["event_observed"].astype(bool)
        ]
        group_horizons = horizon_metrics.loc[
            horizon_metrics["evaluation_group"].eq(evaluation_group)
        ]
        rows.append(
            {
                "evaluation_group": evaluation_group,
                "battery_count": len(subset_batteries),
                "event_battery_count": len(event_batteries),
                "expected_rul_mae": _weighted_average(
                    event_rows["expected_rul_absolute_error"],
                    event_rows["sample_weight"],
                ),
                "median_rul_mae": _weighted_average(
                    event_rows["median_rul_absolute_error"],
                    event_rows["sample_weight"],
                ),
                "expected_rul_bias": _weighted_average(
                    event_rows["expected_rul_error"],
                    event_rows["sample_weight"],
                ),
                "median_rul_bias": _weighted_average(
                    event_rows["median_rul_error"],
                    event_rows["sample_weight"],
                ),
                "mean_horizon_brier_score": float(
                    group_horizons["weighted_brier_score"].mean()
                ),
                "mean_rul_decrease_fraction": float(
                    subset_batteries[
                        "rul_decrease_fraction"
                    ].mean()
                ),
                # Backward-compatible alias for earlier evaluation artifacts.
                "mean_trajectory_consistency": float(
                    subset_batteries[
                        "rul_decrease_fraction"
                    ].mean()
                ),
                "metric_scope": EXPLORATORY_METRIC_SCOPE,
            }
        )
    return pd.DataFrame(rows)
