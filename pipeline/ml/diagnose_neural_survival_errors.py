"""Read-only post-hoc diagnostics for difficult neural-survival test batteries.

This module intentionally consumes already-fitted fold artifacts.  It never
fits a scaler, trains a model, changes a target, or changes cohort membership.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS
from pipeline.ml.survival_cycle_eligibility import (
    ML_CYCLE_ELIGIBILITY_POLICY,
    RAW_EVENT_QUALITY_AUDIT_POLICY,
    apply_ml_cycle_eligibility_policy,
)
from pipeline.ml.discrete_time_survival import (
    DiscreteTimeSurvivalMLP,
    event_probability_by_horizon,
    expected_rul_from_survival,
    hazards_to_survival,
    logits_to_hazards,
    median_rul_from_survival,
    model_parameter_count,
)


DIAGNOSTIC_BATTERIES = ("B0045", "B0051")
HORIZONS = (10, 20, 50, 100, 200)
PROTOCOL_COLUMNS = (
    "experiment_group",
    "ambient_temperature_c",
    "discharge_profile_type",
    "discharge_current_a",
    "cutoff_voltage_v",
    "termination_type",
)
OUTCOME_COLUMNS = frozenset(
    {
        "event_observed",
        "event_cycle",
        "remaining_observed_duration",
        "actual_rul",
        "actual_remaining_duration",
        "validated_event_cycle",
    }
)
BASELINE_COMPARISON_ABSOLUTE_TOLERANCE_AH = 1e-12
BASELINE_COMPARISON_RELATIVE_TOLERANCE = 1e-9
MANUAL_REVIEW_BASELINE_RELATIVE_DIFFERENCE = 0.05
SURVIVAL_ARTIFACT_NUMERIC_INVARIANCE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class FoldContext:
    """Validated fold metadata and its disjoint battery roles."""

    fold_number: int
    candidate_id: str
    hidden_layers: tuple[int, ...]
    dropout: float
    learning_rate: float
    parameter_count: int
    feature_names: tuple[str, ...]
    interval_width: int
    maximum_horizon: int
    number_of_intervals: int
    train_battery_ids: tuple[str, ...]
    validation_battery_ids: tuple[str, ...]
    test_battery_ids: tuple[str, ...]
    best_epoch: int
    best_validation_nll: float
    test_data_used_for_selection: bool

    @property
    def role_by_battery(self) -> dict[str, str]:
        return {
            **{battery: "train" for battery in self.train_battery_ids},
            **{
                battery: "validation"
                for battery in self.validation_battery_ids
            },
            **{battery: "test" for battery in self.test_battery_ids},
        }


@dataclass(frozen=True)
class RegeneratedPredictions:
    """Predictions and interval-end survival values from a stored checkpoint."""

    predictions: pd.DataFrame
    logits: np.ndarray
    hazards: np.ndarray
    survival: np.ndarray


@dataclass(frozen=True)
class DiagnosticResult:
    """Frames and evidence produced by one deterministic diagnostic run."""

    context: FoldContext
    landmark_diagnostic: pd.DataFrame
    feature_shift: pd.DataFrame
    comparators: pd.DataFrame
    target_evidence: pd.DataFrame
    survival_curves: pd.DataFrame
    reproduction_tolerance: float


def _require_columns(
    frame: pd.DataFrame,
    required: Sequence[str] | set[str],
    source_name: str,
) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: "
            + ", ".join(missing)
        )


def _as_id_tuple(values: Sequence[object]) -> tuple[str, ...]:
    return tuple(str(value) for value in values)


def _optional_bool(value: object) -> bool | None:
    if value is None or pd.isna(value):
        return None
    return bool(value)


def _optional_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def classify_target_quality(
    evidence: Mapping[str, object],
) -> tuple[str, str]:
    """Classify target support using only calculated evidence."""
    persistent = _optional_bool(evidence.get("persistent_event_confirmed"))
    cohort_event = _optional_float(evidence.get("cohort_event_cycle"))
    audit_event = _optional_float(
        evidence.get("independent_audit_event_cycle")
    )
    event_difference = _optional_float(
        evidence.get("event_cycle_difference")
    )
    baseline_difference = _optional_float(
        evidence.get("baseline_relative_difference")
    )

    manual_reasons: list[str] = []
    if persistent is False:
        manual_reasons.append(
            "the cohort event is not persistently confirmed"
        )
    if cohort_event is not None and audit_event is None:
        manual_reasons.append(
            "the independent raw audit has no comparable event"
        )
    if event_difference is not None and event_difference > 1:
        manual_reasons.append(
            "the two policies date the event more than one cycle apart"
        )
    if (
        baseline_difference is not None
        and baseline_difference
        > MANUAL_REVIEW_BASELINE_RELATIVE_DIFFERENCE
    ):
        manual_reasons.append(
            "the baseline capacities differ by more than 5% relative to "
            "the cohort baseline"
        )
    if manual_reasons:
        return (
            "target requires manual review",
            "Manual review is required because "
            + "; ".join(manual_reasons)
            + ".",
        )

    unusual_reasons: list[str] = []
    if persistent is True:
        if event_difference == 1:
            unusual_reasons.append(
                "the independent raw audit dates the event one cycle apart"
            )
        if _optional_bool(evidence.get("event_cycle_has_bad_flags")) is True:
            unusual_reasons.append(
                "an event-cycle candidate has bad-cycle flags under one "
                "of the policies"
            )
        if (
            _optional_bool(
                evidence.get("first_crossing_before_model_entry")
            )
            is True
            and _optional_bool(
                evidence.get("first_crossing_persistently_confirmed")
            )
            is False
        ):
            unusual_reasons.append(
                "the first crossing occurred before model entry but was "
                "not persistent"
            )
        if _optional_bool(evidence.get("software_crash_termination")) is True:
            unusual_reasons.append(
                "observation ended following a software crash"
            )
        if (
            _optional_bool(evidence.get("audit_policy_disagreement")) is True
            and not unusual_reasons
        ):
            unusual_reasons.append(
                "the authoritative ML and independent raw-audit policies "
                "disagree"
            )
    if unusual_reasons:
        return (
            "target is supported but unusual",
            "The cohort event is persistently confirmed, but "
            + "; ".join(unusual_reasons)
            + ".",
        )

    if persistent is True:
        rationale = (
            "The cohort event is persistently confirmed and no material "
            "policy disagreement or unusual condition was found."
        )
    else:
        rationale = (
            "No evidence condition requiring escalation was present."
        )
    return "target appears well supported", rationale


def assert_survival_artifact_invariants(
    existing_cohort: pd.DataFrame,
    regenerated_cohort: pd.DataFrame,
    existing_landmarks: pd.DataFrame,
    regenerated_landmarks: pd.DataFrame,
    *,
    numeric_tolerance: float = (
        SURVIVAL_ARTIFACT_NUMERIC_INVARIANCE_TOLERANCE
    ),
) -> None:
    """Fail before writes if cohort, targets, landmarks, or features changed."""
    cohort_exact = (
        "battery_id",
        "cohort_status",
        "event_observed",
        "validated_event_cycle",
    )
    cohort_numeric = (
        "early_baseline_capacity_ah",
        "selected_threshold_capacity_ah",
    )
    landmark_keys = ("battery_id", "prediction_cycle")
    landmark_exact = (
        "event_cycle",
        "remaining_observed_duration",
    )
    landmark_numeric = ("sample_weight", *FEATURE_COLUMNS)
    for name, frame, columns in (
        (
            "existing cohort",
            existing_cohort,
            set((*cohort_exact, *cohort_numeric)),
        ),
        (
            "regenerated cohort",
            regenerated_cohort,
            set((*cohort_exact, *cohort_numeric)),
        ),
        (
            "existing landmarks",
            existing_landmarks,
            set((*landmark_keys, *landmark_exact, *landmark_numeric)),
        ),
        (
            "regenerated landmarks",
            regenerated_landmarks,
            set((*landmark_keys, *landmark_exact, *landmark_numeric)),
        ),
    ):
        _require_columns(frame, columns, name)

    old_cohort = existing_cohort.sort_values("battery_id").reset_index(
        drop=True
    )
    new_cohort = regenerated_cohort.sort_values("battery_id").reset_index(
        drop=True
    )
    if len(old_cohort) != len(new_cohort):
        raise ValueError("cohort invariant failed: battery count changed")
    for column in cohort_exact:
        try:
            pd.testing.assert_series_equal(
                old_cohort[column],
                new_cohort[column],
                check_dtype=False,
                check_names=False,
            )
        except AssertionError as error:
            raise ValueError(
                f"cohort invariant failed for {column}"
            ) from error
    for column in cohort_numeric:
        if not np.allclose(
            pd.to_numeric(old_cohort[column], errors="coerce"),
            pd.to_numeric(new_cohort[column], errors="coerce"),
            rtol=0,
            atol=numeric_tolerance,
            equal_nan=True,
        ):
            raise ValueError(
                f"cohort numeric invariant failed for {column}"
            )

    old_landmarks = existing_landmarks.sort_values(
        list(landmark_keys)
    ).reset_index(drop=True)
    new_landmarks = regenerated_landmarks.sort_values(
        list(landmark_keys)
    ).reset_index(drop=True)
    if len(old_landmarks) != len(new_landmarks):
        raise ValueError("landmark invariant failed: row count changed")
    for column in (*landmark_keys, *landmark_exact):
        try:
            pd.testing.assert_series_equal(
                old_landmarks[column],
                new_landmarks[column],
                check_dtype=False,
                check_names=False,
            )
        except AssertionError as error:
            raise ValueError(
                f"landmark invariant failed for {column}"
            ) from error
    for column in landmark_numeric:
        if not np.allclose(
            pd.to_numeric(old_landmarks[column], errors="coerce"),
            pd.to_numeric(new_landmarks[column], errors="coerce"),
            rtol=0,
            atol=numeric_tolerance,
            equal_nan=True,
        ):
            raise ValueError(
                f"landmark numeric invariant failed for {column}"
            )


def validate_fold_membership(
    train_battery_ids: Sequence[object],
    validation_battery_ids: Sequence[object],
    test_battery_ids: Sequence[object],
    *,
    diagnostic_battery_ids: Sequence[object] = DIAGNOSTIC_BATTERIES,
) -> None:
    """Reject role overlap and require each diagnostic battery to be test-only."""
    train = set(_as_id_tuple(train_battery_ids))
    validation = set(_as_id_tuple(validation_battery_ids))
    test = set(_as_id_tuple(test_battery_ids))
    if train & validation or train & test or validation & test:
        raise ValueError("fold train/validation/test battery overlap detected")
    requested = set(_as_id_tuple(diagnostic_battery_ids))
    missing = sorted(requested - test)
    if missing:
        raise ValueError(
            "diagnostic batteries are not in the fold test split: "
            + ", ".join(missing)
        )


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a trusted, repository-local selected-model checkpoint on CPU."""
    checkpoint = torch.load(
        path, map_location=torch.device("cpu"), weights_only=False
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    return checkpoint


def build_fold_context(
    metadata: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    *,
    diagnostic_battery_ids: Sequence[str] = DIAGNOSTIC_BATTERIES,
) -> FoldContext:
    """Validate duplicate model metadata and return an immutable fold context."""
    shared_keys = (
        "candidate_id",
        "hidden_layers",
        "dropout",
        "learning_rate",
        "trainable_parameter_count",
        "feature_names",
        "fold_number",
        "train_battery_ids",
        "validation_battery_ids",
        "test_battery_ids",
        "best_epoch",
    )
    for key in shared_keys:
        if key not in metadata or key not in checkpoint:
            raise ValueError(f"stored fold artifacts are missing {key}")
        left = metadata[key]
        right = checkpoint[key]
        if isinstance(left, float) or isinstance(right, float):
            if not np.isclose(float(left), float(right), rtol=0, atol=1e-12):
                raise ValueError(f"metadata and checkpoint disagree on {key}")
        elif left != right:
            raise ValueError(f"metadata and checkpoint disagree on {key}")

    config = metadata.get("training_config", {})
    interval_width = int(checkpoint["interval_width"])
    maximum_horizon = int(checkpoint["maximum_horizon"])
    number_of_intervals = int(checkpoint["number_of_intervals"])
    for key, value in (
        ("interval_width", interval_width),
        ("maximum_horizon", maximum_horizon),
        ("number_of_intervals", number_of_intervals),
    ):
        if key in config and int(config[key]) != value:
            raise ValueError(
                f"metadata training_config and checkpoint disagree on {key}"
            )

    train_ids = _as_id_tuple(metadata["train_battery_ids"])
    validation_ids = _as_id_tuple(metadata["validation_battery_ids"])
    test_ids = _as_id_tuple(metadata["test_battery_ids"])
    validate_fold_membership(
        train_ids,
        validation_ids,
        test_ids,
        diagnostic_battery_ids=diagnostic_battery_ids,
    )
    feature_names = _as_id_tuple(metadata["feature_names"])
    if feature_names != tuple(FEATURE_COLUMNS):
        raise ValueError(
            "stored fold feature order does not match the exact 11 model "
            "feature columns"
        )
    return FoldContext(
        fold_number=int(metadata["fold_number"]),
        candidate_id=str(metadata["candidate_id"]),
        hidden_layers=tuple(int(value) for value in metadata["hidden_layers"]),
        dropout=float(metadata["dropout"]),
        learning_rate=float(metadata["learning_rate"]),
        parameter_count=int(metadata["trainable_parameter_count"]),
        feature_names=feature_names,
        interval_width=interval_width,
        maximum_horizon=maximum_horizon,
        number_of_intervals=number_of_intervals,
        train_battery_ids=train_ids,
        validation_battery_ids=validation_ids,
        test_battery_ids=test_ids,
        best_epoch=int(metadata["best_epoch"]),
        best_validation_nll=float(metadata["best_validation_nll"]),
        test_data_used_for_selection=bool(
            metadata.get("test_data_used_for_selection", True)
        ),
    )


def validate_training_fitted_scaler(
    scaler: StandardScaler,
    landmarks: pd.DataFrame,
    context: FoldContext,
    *,
    tolerance: float = 1e-12,
) -> None:
    """Verify a loaded scaler equals training-row statistics without refitting."""
    if not isinstance(scaler, StandardScaler):
        raise ValueError("stored scaler is not a StandardScaler")
    stored_names = tuple(str(value) for value in scaler.feature_names_in_)
    if stored_names != context.feature_names:
        raise ValueError("stored scaler feature order conflicts with metadata")
    train_rows = landmarks.loc[
        landmarks["battery_id"].astype(str).isin(context.train_battery_ids),
        list(context.feature_names),
    ].astype(float)
    if train_rows.empty:
        raise ValueError("fold training batteries contain no landmarks")
    expected_mean = train_rows.to_numpy().mean(axis=0)
    expected_var = train_rows.to_numpy().var(axis=0)
    if int(np.asarray(scaler.n_samples_seen_).max()) != len(train_rows):
        raise ValueError("stored scaler sample count is not training-only")
    if not np.allclose(
        scaler.mean_, expected_mean, rtol=0, atol=tolerance
    ):
        raise ValueError("stored scaler mean is not the training-only mean")
    if not np.allclose(
        scaler.var_, expected_var, rtol=0, atol=tolerance
    ):
        raise ValueError("stored scaler variance is not training-only")


def reconstruct_model(
    checkpoint: Mapping[str, Any],
    context: FoldContext,
) -> DiscreteTimeSurvivalMLP:
    """Reconstruct the exact architecture and load stored selected weights."""
    model = DiscreteTimeSurvivalMLP(
        number_of_features=len(context.feature_names),
        number_of_intervals=context.number_of_intervals,
        hidden_layers=context.hidden_layers,
        dropout=context.dropout,
    )
    if model_parameter_count(model) != context.parameter_count:
        raise ValueError("reconstructed model parameter count is inconsistent")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def regenerate_predictions(
    landmarks: pd.DataFrame,
    scaler: StandardScaler,
    checkpoint: Mapping[str, Any],
    context: FoldContext,
) -> RegeneratedPredictions:
    """Run inference through stored scaler and checkpoint, never fitting either."""
    _require_columns(
        landmarks,
        {"battery_id", "prediction_cycle", *context.feature_names},
        "landmarks",
    )
    features = scaler.transform(
        landmarks.loc[:, context.feature_names].astype(float)
    )
    feature_tensor = torch.as_tensor(features, dtype=torch.float32)
    model = reconstruct_model(checkpoint, context)
    with torch.no_grad():
        logits_tensor = model(feature_tensor)
        hazards_tensor = logits_to_hazards(logits_tensor)
        survival_tensor = hazards_to_survival(hazards_tensor)
        expected_tensor = expected_rul_from_survival(
            survival_tensor,
            interval_width=context.interval_width,
            maximum_horizon=context.maximum_horizon,
        )
        median_tensor = median_rul_from_survival(
            survival_tensor,
            interval_width=context.interval_width,
            maximum_horizon=context.maximum_horizon,
        )
        probabilities = {
            horizon: event_probability_by_horizon(
                survival_tensor,
                horizon,
                interval_width=context.interval_width,
                maximum_horizon=context.maximum_horizon,
            )
            for horizon in HORIZONS
        }
    predictions = pd.DataFrame(
        {
            "battery_id": landmarks["battery_id"].astype(str).to_numpy(),
            "prediction_cycle": pd.to_numeric(
                landmarks["prediction_cycle"], errors="raise"
            ).to_numpy(dtype=np.int64),
            "regenerated_predicted_restricted_expected_rul": (
                expected_tensor.numpy()
            ),
            "regenerated_predicted_median_rul": median_tensor.numpy(),
            **{
                f"regenerated_event_probability_{horizon}": values.numpy()
                for horizon, values in probabilities.items()
            },
        }
    )
    return RegeneratedPredictions(
        predictions=predictions,
        logits=logits_tensor.numpy(),
        hazards=hazards_tensor.numpy(),
        survival=survival_tensor.numpy(),
    )


def calculate_landmark_errors(
    landmarks: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Join stored predictions and add event-only landmark errors."""
    required_landmarks = {
        "battery_id",
        "prediction_cycle",
        "event_cycle",
        "event_observed",
        "remaining_observed_duration",
        "sample_weight",
    }
    required_predictions = {
        "battery_id",
        "prediction_cycle",
        "fold_number",
        "predicted_restricted_expected_rul",
        "predicted_median_rul",
        *(f"event_probability_{horizon}" for horizon in HORIZONS),
    }
    _require_columns(landmarks, required_landmarks, "landmarks")
    _require_columns(predictions, required_predictions, "predictions")
    keys = ["battery_id", "prediction_cycle"]
    if landmarks.duplicated(keys).any() or predictions.duplicated(keys).any():
        raise ValueError("landmark/prediction keys must be unique")
    joined = landmarks.loc[
        :,
        [
            "battery_id",
            "prediction_cycle",
            "event_cycle",
            "event_observed",
            "remaining_observed_duration",
            "sample_weight",
        ],
    ].merge(
        predictions.loc[
            :,
            [
                "battery_id",
                "prediction_cycle",
                "fold_number",
                "predicted_restricted_expected_rul",
                "predicted_median_rul",
                *(f"event_probability_{horizon}" for horizon in HORIZONS),
            ],
        ],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("one or more diagnostic landmarks lack predictions")
    joined = joined.drop(columns="_merge")
    event_mask = joined["event_observed"].astype(bool)
    duration = pd.to_numeric(
        joined["remaining_observed_duration"], errors="raise"
    ).astype(float)
    expected = joined["predicted_restricted_expected_rul"].astype(float)
    median = joined["predicted_median_rul"].astype(float)
    joined["actual_remaining_duration"] = duration.where(event_mask)
    joined["expected_rul_error"] = (expected - duration).where(event_mask)
    joined["median_rul_error"] = (median - duration).where(event_mask)
    prediction_cycle = joined["prediction_cycle"].astype(float)
    joined["predicted_expected_eol_cycle"] = prediction_cycle + expected
    joined["predicted_median_eol_cycle"] = prediction_cycle + median
    joined["event_cycle"] = joined["event_cycle"].where(event_mask)
    columns = [
        "battery_id",
        "prediction_cycle",
        "fold_number",
        "event_cycle",
        "event_observed",
        "actual_remaining_duration",
        "predicted_restricted_expected_rul",
        "predicted_median_rul",
        "expected_rul_error",
        "median_rul_error",
        "predicted_expected_eol_cycle",
        "predicted_median_eol_cycle",
        *(f"event_probability_{horizon}" for horizon in HORIZONS),
        "sample_weight",
    ]
    return joined.sort_values(keys).reset_index(drop=True).loc[:, columns]


def compare_regenerated_to_stored(
    stored_predictions: pd.DataFrame,
    regenerated: pd.DataFrame,
    *,
    tolerance: float = 1e-6,
) -> tuple[pd.DataFrame, float]:
    """Attach regenerated values and verify stored values within tolerance."""
    keys = ["battery_id", "prediction_cycle"]
    joined = stored_predictions.merge(
        regenerated, on=keys, how="inner", validate="one_to_one"
    )
    if len(joined) != len(stored_predictions):
        raise ValueError("regenerated prediction join is incomplete")
    pairs = [
        (
            "predicted_restricted_expected_rul",
            "regenerated_predicted_restricted_expected_rul",
        ),
        ("predicted_median_rul", "regenerated_predicted_median_rul"),
        *[
            (
                f"event_probability_{horizon}",
                f"regenerated_event_probability_{horizon}",
            )
            for horizon in HORIZONS
        ],
    ]
    differences = []
    for stored, rebuilt in pairs:
        difference = np.abs(
            joined[stored].to_numpy(dtype=float)
            - joined[rebuilt].to_numpy(dtype=float)
        )
        joined[f"{stored}_reproduction_abs_diff"] = difference
        differences.extend(difference.tolist())
    maximum = float(max(differences, default=0.0))
    if maximum > tolerance:
        raise ValueError(
            "regenerated predictions differ from stored predictions by "
            f"{maximum:.9g}, exceeding tolerance {tolerance:.9g}"
        )
    return joined, maximum


def _comparison_groups(
    landmarks: pd.DataFrame,
    context: FoldContext,
    diagnostic_battery_ids: Sequence[str],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    other_test = tuple(
        battery
        for battery in context.test_battery_ids
        if battery not in set(diagnostic_battery_ids)
    )
    return (
        ("fold4_training_batteries", context.train_battery_ids),
        ("fold4_validation_batteries", context.validation_battery_ids),
        (diagnostic_battery_ids[0], (diagnostic_battery_ids[0],)),
        (diagnostic_battery_ids[1], (diagnostic_battery_ids[1],)),
        ("other_fold4_test_batteries", other_test),
    )


def calculate_feature_shift(
    landmarks: pd.DataFrame,
    scaler: StandardScaler,
    context: FoldContext,
    *,
    diagnostic_battery_ids: Sequence[str] = DIAGNOSTIC_BATTERIES,
) -> pd.DataFrame:
    """Calculate original-scale and stored-training-scaled feature summaries."""
    _require_columns(
        landmarks,
        {"battery_id", *context.feature_names},
        "landmarks",
    )
    train = landmarks.loc[
        landmarks["battery_id"].astype(str).isin(context.train_battery_ids)
    ]
    train_values = train.loc[:, context.feature_names].astype(float)
    train_min = train_values.min()
    train_max = train_values.max()
    rows: list[dict[str, object]] = []
    for label, battery_ids in _comparison_groups(
        landmarks, context, diagnostic_battery_ids
    ):
        subset = landmarks.loc[
            landmarks["battery_id"].astype(str).isin(battery_ids)
        ]
        if subset.empty:
            raise ValueError(f"feature-shift group {label} has no landmarks")
        original = subset.loc[:, context.feature_names].astype(float)
        scaled_array = scaler.transform(original)
        scaled = pd.DataFrame(
            scaled_array, columns=context.feature_names, index=subset.index
        )
        for feature in context.feature_names:
            values = original[feature].to_numpy(dtype=float)
            z_scores = scaled[feature].to_numpy(dtype=float)
            outside = (values < float(train_min[feature])) | (
                values > float(train_max[feature])
            )
            rows.append(
                {
                    "comparison_group": label,
                    "feature_name": feature,
                    "landmark_count": len(subset),
                    "battery_count": subset["battery_id"].nunique(),
                    "train_original_mean": float(scaler.mean_[
                        context.feature_names.index(feature)
                    ]),
                    "train_original_std": float(scaler.scale_[
                        context.feature_names.index(feature)
                    ]),
                    "train_original_min": float(train_min[feature]),
                    "train_original_max": float(train_max[feature]),
                    "group_original_mean": float(values.mean()),
                    "group_original_min": float(values.min()),
                    "group_original_max": float(values.max()),
                    "group_scaled_mean": float(z_scores.mean()),
                    "group_scaled_min": float(z_scores.min()),
                    "group_scaled_max": float(z_scores.max()),
                    "maximum_absolute_training_scaled_z_score": float(
                        np.abs(z_scores).max()
                    ),
                    "fraction_outside_training_original_min_max": float(
                        outside.mean()
                    ),
                    "fraction_absolute_training_scaled_z_gt_2": float(
                        (np.abs(z_scores) > 2).mean()
                    ),
                    "fraction_absolute_training_scaled_z_gt_3": float(
                        (np.abs(z_scores) > 3).mean()
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["comparison_group", "feature_name"]
    ).reset_index(drop=True)


def calculate_causal_summary_vectors(
    landmarks: pd.DataFrame,
    scaler: StandardScaler,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Return one mean scaled-feature vector per battery, using no outcome."""
    forbidden = OUTCOME_COLUMNS.intersection(feature_names)
    if forbidden:
        raise ValueError(
            "feature-distance inputs include outcomes: "
            + ", ".join(sorted(forbidden))
        )
    _require_columns(
        landmarks, {"battery_id", *feature_names}, "landmarks"
    )
    scaled = scaler.transform(landmarks.loc[:, feature_names].astype(float))
    values = pd.DataFrame(scaled, columns=feature_names)
    values.insert(0, "battery_id", landmarks["battery_id"].astype(str).values)
    return (
        values.groupby("battery_id", as_index=False, sort=True)
        .agg({feature: "mean" for feature in feature_names})
    )


def select_nearest_feature_comparators(
    target_battery_id: str,
    summary_vectors: pd.DataFrame,
    candidate_battery_ids: Sequence[str],
    *,
    feature_names: Sequence[str],
    maximum_comparators: int = 5,
) -> pd.DataFrame:
    """Select Euclidean neighbors using scaled features and no outcomes."""
    if OUTCOME_COLUMNS.intersection(summary_vectors.columns):
        raise ValueError("summary vectors must not contain outcomes")
    _require_columns(
        summary_vectors,
        {"battery_id", *feature_names},
        "summary vectors",
    )
    indexed = summary_vectors.set_index("battery_id")
    if target_battery_id not in indexed.index:
        raise ValueError(f"target {target_battery_id} lacks a summary vector")
    candidates = sorted(
        set(str(value) for value in candidate_battery_ids)
        - {target_battery_id}
    )
    candidates = [value for value in candidates if value in indexed.index]
    target = indexed.loc[
        target_battery_id, list(feature_names)
    ].to_numpy(dtype=float)
    rows = []
    for battery_id in candidates:
        candidate = indexed.loc[
            battery_id, list(feature_names)
        ].to_numpy(dtype=float)
        rows.append(
            {
                "battery_id": battery_id,
                "feature_distance": float(
                    np.linalg.norm(candidate - target, ord=2)
                ),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["feature_distance", "battery_id"])
        .head(maximum_comparators)
        .reset_index(drop=True)
    )


def _metadata_value_equal(left: object, right: object) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    return left == right


def _numeric_protocol_distance(
    left: object,
    right: object,
    scale: float,
) -> float:
    if pd.isna(left) and pd.isna(right):
        return 0.0
    if pd.isna(left) or pd.isna(right):
        return 1.0
    return abs(float(left) - float(right)) / max(scale, 1.0)


def protocol_distances(
    target_battery_id: str,
    metadata: pd.DataFrame,
    candidate_battery_ids: Sequence[str],
) -> pd.DataFrame:
    """Rank protocol similarity without consulting outcomes."""
    _require_columns(
        metadata, {"battery_id", *PROTOCOL_COLUMNS}, "experiment metadata"
    )
    indexed = metadata.drop_duplicates("battery_id").set_index("battery_id")
    if target_battery_id not in indexed.index:
        raise ValueError(f"metadata lacks target {target_battery_id}")
    target = indexed.loc[target_battery_id]
    temperature_scale = float(
        metadata["ambient_temperature_c"].max()
        - metadata["ambient_temperature_c"].min()
    )
    current_scale = float(
        metadata["discharge_current_a"].max()
        - metadata["discharge_current_a"].min()
    )
    cutoff_scale = float(
        metadata["cutoff_voltage_v"].max()
        - metadata["cutoff_voltage_v"].min()
    )
    rows = []
    for battery_id in sorted(set(candidate_battery_ids)):
        if battery_id == target_battery_id or battery_id not in indexed.index:
            continue
        candidate = indexed.loc[battery_id]
        group_mismatch = not _metadata_value_equal(
            target["experiment_group"], candidate["experiment_group"]
        )
        distance = 4.0 * float(group_mismatch)
        distance += float(
            not _metadata_value_equal(
                target["discharge_profile_type"],
                candidate["discharge_profile_type"],
            )
        )
        distance += float(
            not _metadata_value_equal(
                target["termination_type"], candidate["termination_type"]
            )
        )
        distance += _numeric_protocol_distance(
            target["ambient_temperature_c"],
            candidate["ambient_temperature_c"],
            temperature_scale,
        )
        distance += _numeric_protocol_distance(
            target["discharge_current_a"],
            candidate["discharge_current_a"],
            current_scale,
        )
        distance += _numeric_protocol_distance(
            target["cutoff_voltage_v"],
            candidate["cutoff_voltage_v"],
            cutoff_scale,
        )
        rows.append(
            {
                "battery_id": battery_id,
                "protocol_distance": float(distance),
                "same_experiment_group": not group_mismatch,
                "exact_full_protocol_match": all(
                    _metadata_value_equal(
                        target[column], candidate[column]
                    )
                    for column in PROTOCOL_COLUMNS
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["protocol_distance", "battery_id"]
    ).reset_index(drop=True)


def build_comparator_table(
    landmarks: pd.DataFrame,
    metadata: pd.DataFrame,
    scaler: StandardScaler,
    context: FoldContext,
    *,
    diagnostic_battery_ids: Sequence[str] = DIAGNOSTIC_BATTERIES,
    maximum_comparators: int = 5,
) -> pd.DataFrame:
    """Select protocol and feature comparators from train/validation batteries."""
    summary = calculate_causal_summary_vectors(
        landmarks, scaler, context.feature_names
    )
    candidate_ids = (
        context.train_battery_ids + context.validation_battery_ids
    )
    roles = context.role_by_battery
    battery_outcomes = (
        landmarks.groupby("battery_id", as_index=False, sort=True)
        .agg(
            event_observed=("event_observed", "first"),
            event_cycle=("event_cycle", "first"),
            landmark_count=("battery_id", "size"),
        )
        .set_index("battery_id")
    )
    metadata_indexed = metadata.drop_duplicates("battery_id").set_index(
        "battery_id"
    )
    rows: list[dict[str, object]] = []
    for target in diagnostic_battery_ids:
        all_protocol = protocol_distances(target, metadata, candidate_ids)
        nearest_feature = select_nearest_feature_comparators(
            target,
            summary,
            candidate_ids,
            feature_names=context.feature_names,
            maximum_comparators=maximum_comparators,
        )
        feature_lookup = select_nearest_feature_comparators(
            target,
            summary,
            candidate_ids,
            feature_names=context.feature_names,
            maximum_comparators=len(candidate_ids),
        ).set_index("battery_id")["feature_distance"]
        protocol_lookup = all_protocol.set_index("battery_id")
        method_frames = (
            (
                "closest_experimental_protocol",
                all_protocol.head(maximum_comparators),
            ),
            ("nearest_scaled_feature_summary", nearest_feature),
        )
        for method, selected in method_frames:
            for rank, selection in enumerate(
                selected.itertuples(index=False), start=1
            ):
                battery_id = str(selection.battery_id)
                protocol = protocol_lookup.loc[battery_id]
                outcome = battery_outcomes.loc[battery_id]
                metadata_row = metadata_indexed.loc[battery_id]
                rows.append(
                    {
                        "target_battery_id": target,
                        "comparator_method": method,
                        "comparator_rank": rank,
                        "battery_id": battery_id,
                        "fold_role": roles[battery_id],
                        **{
                            column: metadata_row[column]
                            for column in PROTOCOL_COLUMNS
                        },
                        "same_experiment_group": bool(
                            protocol["same_experiment_group"]
                        ),
                        "exact_full_protocol_match": bool(
                            protocol["exact_full_protocol_match"]
                        ),
                        "protocol_distance": float(
                            protocol["protocol_distance"]
                        ),
                        "feature_distance": float(
                            feature_lookup.loc[battery_id]
                        ),
                        "event_observed": bool(outcome["event_observed"]),
                        "landmark_count": int(outcome["landmark_count"]),
                        "event_cycle": outcome["event_cycle"],
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["target_battery_id", "comparator_method", "comparator_rank"]
    ).reset_index(drop=True)


def inspect_target_evidence(
    diagnostic_battery_ids: Sequence[str],
    cohort_audit: pd.DataFrame,
    event_quality_audit: pd.DataFrame,
    event_candidates: pd.DataFrame,
    health_cycles: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize target evidence without changing any stored target value."""
    _require_columns(
        cohort_audit,
        {
            "battery_id",
            "early_baseline_capacity_ah",
            "selected_threshold_capacity_ah",
            "validated_event_cycle",
            "model_entry_cycle",
            "usable_cycles_before_event_or_censoring",
            "termination_type",
        },
        "survival cohort audit",
    )
    _require_columns(
        health_cycles,
        {"battery_id", "original_discharge_cycle_number", "capacity_ah"},
        "health cycles",
    )
    _require_columns(
        event_quality_audit,
        {
            "battery_id",
            "endpoint_definition",
            "validation_rule",
            "early_causal_baseline_ah",
            "event_cycle",
        },
        "event quality audit",
    )
    _require_columns(
        event_candidates,
        {
            "battery_id",
            "endpoint_definition",
            "candidate_crossing_cycle",
            "bad_cycle_flags",
            "excluded_by_bad_cycle_flags",
        },
        "event quality candidates",
    )
    health_cycles = apply_ml_cycle_eligibility_policy(health_cycles)
    selected_audit = event_quality_audit.loc[
        event_quality_audit["endpoint_definition"].eq(
            "relative_capacity_le_80pct_early_baseline"
        )
        & event_quality_audit["validation_rule"].eq("rule_two_of_next_three")
    ].set_index("battery_id")
    cohort = cohort_audit.set_index("battery_id")
    rows = []
    for battery_id in diagnostic_battery_ids:
        row = cohort.loc[battery_id]
        ordered = (
            health_cycles.loc[
                health_cycles["battery_id"].astype(str).eq(battery_id),
                ["original_discharge_cycle_number", "capacity_ah"],
            ]
            .sort_values("original_discharge_cycle_number")
            .reset_index(drop=True)
        )
        capacities = ordered["capacity_ah"].to_numpy(dtype=float)
        cycles = ordered["original_discharge_cycle_number"].to_numpy(
            dtype=int
        )
        threshold = float(row["selected_threshold_capacity_ah"])
        below_positions = np.flatnonzero(capacities <= threshold)
        first_position = (
            int(below_positions[0]) if len(below_positions) else None
        )
        validated_cycle = (
            int(row["validated_event_cycle"])
            if pd.notna(row["validated_event_cycle"])
            else None
        )
        if validated_cycle is None:
            raise ValueError(
                f"{battery_id} diagnostic target has no cohort event"
            )
        validated_matches = np.flatnonzero(cycles == validated_cycle)
        if len(validated_matches) != 1:
            raise ValueError(
                f"{battery_id} validated event is absent from health cycles"
            )
        event_position = int(validated_matches[0])
        next_three = capacities[event_position + 1 : event_position + 4]
        before = capacities[max(0, event_position - 3) : event_position]
        after = capacities[
            event_position + 1 : min(len(capacities), event_position + 4)
        ]
        candidate_match = event_candidates.loc[
            event_candidates["battery_id"].astype(str).eq(battery_id)
            & pd.to_numeric(
                event_candidates["candidate_crossing_cycle"],
                errors="coerce",
            ).eq(validated_cycle)
            & event_candidates["endpoint_definition"].eq(
                "relative_capacity_le_80pct_early_baseline"
            )
        ]
        audit_row = selected_audit.loc[battery_id]
        audit_baseline = float(audit_row["early_causal_baseline_ah"])
        audit_event_cycle = (
            int(audit_row["event_cycle"])
            if pd.notna(audit_row["event_cycle"])
            else None
        )
        event_cycles = {validated_cycle}
        if audit_event_cycle is not None:
            event_cycles.add(audit_event_cycle)
        raw_event_candidates = event_candidates.loc[
            event_candidates["battery_id"].astype(str).eq(battery_id)
            & event_candidates["endpoint_definition"].eq(
                "relative_capacity_le_80pct_early_baseline"
            )
            & pd.to_numeric(
                event_candidates["candidate_crossing_cycle"],
                errors="coerce",
            ).isin(event_cycles)
        ]
        raw_bad_flags = (
            raw_event_candidates["bad_cycle_flags"].dropna().astype(str)
        )
        raw_bad_flags = raw_bad_flags.loc[raw_bad_flags.str.strip().ne("")]
        bad_flags = ",".join(
            sorted(
                {
                    flag
                    for value in raw_bad_flags
                    for flag in value.split(",")
                    if flag
                }
            )
        )
        event_cycle_has_bad_flags = bool(
            raw_event_candidates["excluded_by_bad_cycle_flags"]
            .fillna(False)
            .astype(bool)
            .any()
        )
        health_bad_columns = [
            column
            for column in health_cycles.columns
            if column.startswith("bad_")
        ]
        health_event_rows = health_cycles.loc[
            health_cycles["battery_id"].astype(str).eq(battery_id)
            & health_cycles["original_discharge_cycle_number"].isin(
                event_cycles
            )
        ]
        if health_bad_columns and not health_event_rows.empty:
            event_cycle_has_bad_flags = event_cycle_has_bad_flags or bool(
                health_event_rows[health_bad_columns]
                .fillna(False)
                .astype(bool)
                .to_numpy()
                .any()
            )

        eligibility_disagreement = False
        for event_cycle in event_cycles:
            ml_eligible = bool((cycles == event_cycle).any())
            raw_cycle = raw_event_candidates.loc[
                pd.to_numeric(
                    raw_event_candidates["candidate_crossing_cycle"],
                    errors="coerce",
                ).eq(event_cycle)
            ]
            if not raw_cycle.empty:
                raw_eligible = not bool(
                    raw_cycle["excluded_by_bad_cycle_flags"]
                    .fillna(False)
                    .astype(bool)
                    .any()
                )
                eligibility_disagreement |= ml_eligible != raw_eligible

        persistent_event_confirmed = bool(
            capacities[event_position] <= threshold
            and int((next_three <= threshold).sum()) >= 2
        )
        if first_position is None:
            first_crossing_cycle = None
            first_crossing_capacity = None
            first_crossing_persistent = False
            first_crossing_before_entry = False
        else:
            first_crossing_cycle = int(cycles[first_position])
            first_crossing_capacity = float(capacities[first_position])
            first_next_three = capacities[
                first_position + 1 : first_position + 4
            ]
            first_crossing_persistent = bool(
                int((first_next_three <= threshold).sum()) >= 2
            )
            first_crossing_before_entry = bool(
                first_crossing_cycle <= int(row["model_entry_cycle"])
            )

        cohort_baseline = float(row["early_baseline_capacity_ah"])
        baseline_absolute_difference = abs(
            cohort_baseline - audit_baseline
        )
        baseline_relative_difference = (
            baseline_absolute_difference / abs(cohort_baseline)
            if np.isfinite(cohort_baseline) and cohort_baseline != 0
            else None
        )
        event_cycle_difference = (
            abs(validated_cycle - audit_event_cycle)
            if audit_event_cycle is not None
            else None
        )
        baseline_disagreement = not np.isclose(
            cohort_baseline,
            audit_baseline,
            rtol=BASELINE_COMPARISON_RELATIVE_TOLERANCE,
            atol=BASELINE_COMPARISON_ABSOLUTE_TOLERANCE_AH,
        )
        audit_policy_disagreement = bool(
            (
                audit_event_cycle is None
                or event_cycle_difference != 0
                or baseline_disagreement
                or eligibility_disagreement
            )
        )
        evidence = {
            "persistent_event_confirmed": persistent_event_confirmed,
            "cohort_event_cycle": validated_cycle,
            "independent_audit_event_cycle": audit_event_cycle,
            "event_cycle_difference": event_cycle_difference,
            "cohort_baseline_capacity_ah": cohort_baseline,
            "independent_audit_baseline_capacity_ah": audit_baseline,
            "baseline_absolute_difference_ah": (
                baseline_absolute_difference
            ),
            "baseline_relative_difference": baseline_relative_difference,
            "event_cycle_has_bad_flags": event_cycle_has_bad_flags,
            "software_crash_termination": (
                str(row["termination_type"]) == "software_crash"
            ),
            "first_crossing_before_model_entry": (
                first_crossing_before_entry
            ),
            "first_crossing_persistently_confirmed": (
                first_crossing_persistent
            ),
            "audit_policy_disagreement": audit_policy_disagreement,
        }
        classification, rationale = classify_target_quality(evidence)
        rows.append(
            {
                "battery_id": battery_id,
                **evidence,
                "ml_cycle_eligibility_policy": (
                    ML_CYCLE_ELIGIBILITY_POLICY
                ),
                "comparison_audit_policy": (
                    RAW_EVENT_QUALITY_AUDIT_POLICY
                ),
                "early_causal_baseline_capacity_ah": cohort_baseline,
                "relative_80pct_threshold_capacity_ah": threshold,
                "first_candidate_crossing_cycle": first_crossing_cycle,
                "first_candidate_crossing_capacity_ah": (
                    first_crossing_capacity
                ),
                "validated_event_cycle": validated_cycle,
                "event_capacity_ah": float(capacities[event_position]),
                "two_of_next_three_below_count": int(
                    (next_three <= threshold).sum()
                ),
                "usable_pre_event_cycles": int(
                    row["usable_cycles_before_event_or_censoring"]
                ),
                "capacities_immediately_before_crossing_ah": (
                    ",".join(f"{value:.6f}" for value in before)
                ),
                "capacities_immediately_after_crossing_ah": (
                    ",".join(f"{value:.6f}" for value in after)
                ),
                "event_cycle_bad_flags": bad_flags,
                "termination_type": str(row["termination_type"]),
                "event_quality_audit_baseline_ah": audit_baseline,
                "event_quality_audit_event_cycle": audit_event_cycle,
                "audit_lineage_baseline_difference_ah": float(
                    cohort_baseline - audit_baseline
                ),
                "target_quality_classification": classification,
                "target_quality_rationale": rationale,
            }
        )
    return pd.DataFrame(rows)


def build_survival_curve_frame(
    landmarks: pd.DataFrame,
    regenerated: RegeneratedPredictions,
    context: FoldContext,
) -> pd.DataFrame:
    """Return first/final interval-end survival curves for each battery."""
    rows = []
    for battery_id, indices in landmarks.groupby(
        "battery_id", sort=True
    ).groups.items():
        ordered = sorted(
            indices,
            key=lambda index: int(landmarks.loc[index, "prediction_cycle"]),
        )
        for position_name, index in (
            ("first", ordered[0]),
            ("final", ordered[-1]),
        ):
            source_position = landmarks.index.get_loc(index)
            source = landmarks.loc[index]
            for interval_index, probability in enumerate(
                regenerated.survival[source_position], start=1
            ):
                rows.append(
                    {
                        "battery_id": str(battery_id),
                        "landmark_position": position_name,
                        "prediction_cycle": int(source["prediction_cycle"]),
                        "actual_remaining_duration": (
                            float(source["remaining_observed_duration"])
                            if bool(source["event_observed"])
                            else np.nan
                        ),
                        "future_cycles": (
                            interval_index * context.interval_width
                        ),
                        "survival_probability": float(probability),
                    }
                )
    return pd.DataFrame(rows)


def validate_experiment_selection(
    context: FoldContext,
    architecture_search: pd.DataFrame,
    selected_fold_metrics: pd.DataFrame,
) -> None:
    """Verify selected candidate context and that selection did not use test."""
    selected = architecture_search.loc[
        architecture_search["fold_number"].eq(context.fold_number)
        & architecture_search["selected_for_fold"].astype(bool)
    ]
    if len(selected) != 1:
        raise ValueError("fold must have exactly one selected architecture")
    if str(selected.iloc[0]["candidate_id"]) != context.candidate_id:
        raise ValueError("architecture search conflicts with selected metadata")
    metrics = selected_fold_metrics.loc[
        selected_fold_metrics["fold_number"].eq(context.fold_number)
    ]
    if len(metrics) != 1:
        raise ValueError("selected fold metrics must contain fold exactly once")
    metric = metrics.iloc[0]
    if str(metric["selected_candidate_id"]) != context.candidate_id:
        raise ValueError("selected fold metrics conflict with metadata")
    if context.test_data_used_for_selection:
        raise ValueError("metadata says test data was used for selection")


def fold_role_counts(
    landmarks: pd.DataFrame, context: FoldContext
) -> pd.DataFrame:
    """Count batteries and event batteries in each fold role."""
    one = (
        landmarks.groupby("battery_id", as_index=False, sort=True)
        .agg(event_observed=("event_observed", "first"))
        .set_index("battery_id")
    )
    rows = []
    for role, battery_ids in (
        ("train", context.train_battery_ids),
        ("validation", context.validation_battery_ids),
        ("test", context.test_battery_ids),
    ):
        observed = one.loc[list(battery_ids), "event_observed"].astype(bool)
        rows.append(
            {
                "role": role,
                "battery_count": len(battery_ids),
                "event_battery_count": int(observed.sum()),
                "battery_ids": ", ".join(battery_ids),
            }
        )
    return pd.DataFrame(rows)


def run_diagnostics(
    *,
    landmarks: pd.DataFrame,
    stored_oof_predictions: pd.DataFrame,
    selected_fold_metrics: pd.DataFrame,
    architecture_search: pd.DataFrame,
    cohort_audit: pd.DataFrame,
    event_quality_audit: pd.DataFrame,
    event_candidates: pd.DataFrame,
    health_cycles: pd.DataFrame,
    metadata: pd.DataFrame,
    model_metadata: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    scaler: StandardScaler,
    diagnostic_battery_ids: Sequence[str] = DIAGNOSTIC_BATTERIES,
    reproduction_tolerance: float = 1e-6,
) -> DiagnosticResult:
    """Run all deterministic read-only calculations in memory."""
    context = build_fold_context(
        model_metadata,
        checkpoint,
        diagnostic_battery_ids=diagnostic_battery_ids,
    )
    validate_training_fitted_scaler(scaler, landmarks, context)
    validate_experiment_selection(
        context, architecture_search, selected_fold_metrics
    )
    diagnostic_landmarks = (
        landmarks.loc[
            landmarks["battery_id"].astype(str).isin(diagnostic_battery_ids)
        ]
        .sort_values(["battery_id", "prediction_cycle"])
        .reset_index(drop=True)
    )
    fold_predictions = stored_oof_predictions.loc[
        stored_oof_predictions["fold_number"].eq(context.fold_number)
        & stored_oof_predictions["battery_id"].astype(str).isin(
            diagnostic_battery_ids
        )
    ].sort_values(["battery_id", "prediction_cycle"])
    regenerated = regenerate_predictions(
        diagnostic_landmarks, scaler, checkpoint, context
    )
    stored_with_regenerated, maximum_difference = (
        compare_regenerated_to_stored(
            fold_predictions,
            regenerated.predictions,
            tolerance=reproduction_tolerance,
        )
    )
    landmark_diagnostic = calculate_landmark_errors(
        diagnostic_landmarks, stored_with_regenerated
    )
    reproduction_columns = [
        column
        for column in stored_with_regenerated.columns
        if column.startswith("regenerated_")
        or column.endswith("_reproduction_abs_diff")
    ]
    landmark_diagnostic = landmark_diagnostic.merge(
        stored_with_regenerated.loc[
            :, ["battery_id", "prediction_cycle", *reproduction_columns]
        ],
        on=["battery_id", "prediction_cycle"],
        validate="one_to_one",
    )
    feature_shift = calculate_feature_shift(
        landmarks,
        scaler,
        context,
        diagnostic_battery_ids=diagnostic_battery_ids,
    )
    comparators = build_comparator_table(
        landmarks,
        metadata,
        scaler,
        context,
        diagnostic_battery_ids=diagnostic_battery_ids,
    )
    target_evidence = inspect_target_evidence(
        diagnostic_battery_ids,
        cohort_audit,
        event_quality_audit,
        event_candidates,
        health_cycles,
    )
    landmark_diagnostic = landmark_diagnostic.merge(
        target_evidence.loc[
            :,
            [
                "battery_id",
                "ml_cycle_eligibility_policy",
                "comparison_audit_policy",
            ],
        ],
        on="battery_id",
        validate="many_to_one",
    )
    survival_curves = build_survival_curve_frame(
        diagnostic_landmarks, regenerated, context
    )
    return DiagnosticResult(
        context=context,
        landmark_diagnostic=landmark_diagnostic,
        feature_shift=feature_shift,
        comparators=comparators,
        target_evidence=target_evidence,
        survival_curves=survival_curves,
        reproduction_tolerance=maximum_difference,
    )


def load_json(path: Path) -> dict[str, Any]:
    """Load one UTF-8 JSON object."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def load_scaler(path: Path) -> StandardScaler:
    """Load the existing fitted scaler; this function never calls fit."""
    return joblib.load(path)
