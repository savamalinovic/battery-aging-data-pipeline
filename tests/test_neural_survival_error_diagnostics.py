"""Tests for read-only post-hoc neural-survival error diagnostics."""

from __future__ import annotations

import copy
from dataclasses import replace
import inspect
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from pipeline.ml.diagnose_neural_survival_errors import (
    DIAGNOSTIC_BATTERIES,
    FoldContext,
    assert_survival_artifact_invariants,
    build_comparator_table,
    build_fold_context,
    classify_target_quality,
    calculate_causal_summary_vectors,
    calculate_feature_shift,
    calculate_landmark_errors,
    compare_regenerated_to_stored,
    load_checkpoint,
    load_json,
    inspect_target_evidence,
    reconstruct_model,
    regenerate_predictions,
    select_nearest_feature_comparators,
    validate_fold_membership,
    validate_training_fitted_scaler,
)
from pipeline.ml.discrete_time_survival import model_parameter_count


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = PROJECT_ROOT / "models/neural_survival_selected/fold_4"


@pytest.fixture(scope="module")
def real_artifacts() -> dict[str, object]:
    landmarks = pd.read_parquet(
        PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet"
    )
    predictions = pd.read_parquet(
        PROJECT_ROOT
        / "data/ml/neural_survival_selected_oof_predictions.parquet"
    )
    metadata = load_json(MODEL_DIRECTORY / "model_config_metadata.json")
    checkpoint = load_checkpoint(
        MODEL_DIRECTORY / "selected_model_checkpoint.pt"
    )
    scaler = joblib.load(MODEL_DIRECTORY / "fitted_scaler.joblib")
    context = build_fold_context(metadata, checkpoint)
    return {
        "landmarks": landmarks,
        "predictions": predictions,
        "metadata": pd.read_csv(
            PROJECT_ROOT / "configs/battery_experiment_metadata.csv"
        ),
        "checkpoint": checkpoint,
        "scaler": scaler,
        "context": context,
    }


def _small_context() -> FoldContext:
    return FoldContext(
        fold_number=4,
        candidate_id="test",
        hidden_layers=(2,),
        dropout=0.0,
        learning_rate=0.001,
        parameter_count=8,
        feature_names=("feature_a", "feature_b"),
        interval_width=10,
        maximum_horizon=20,
        number_of_intervals=2,
        train_battery_ids=("T1",),
        validation_battery_ids=("V1",),
        test_battery_ids=("O1", "D1", "D2"),
        best_epoch=1,
        best_validation_nll=1.0,
        test_data_used_for_selection=False,
    )


def _small_landmarks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "battery_id": [
                "T1",
                "T1",
                "V1",
                "O1",
                "D1",
                "D2",
            ],
            "feature_a": [0.0, 2.0, 1.0, 2.0, 4.0, -3.0],
            "feature_b": [10.0, 14.0, 12.0, 14.0, 16.0, 8.0],
        }
    )


def test_fold_membership_validation_and_overlap_rejection() -> None:
    validate_fold_membership(
        ["T1"], ["V1"], ["D1", "D2"], diagnostic_battery_ids=["D1", "D2"]
    )
    with pytest.raises(ValueError, match="overlap"):
        validate_fold_membership(
            ["T1", "D1"],
            ["V1"],
            ["D1", "D2"],
            diagnostic_battery_ids=["D1", "D2"],
        )
    with pytest.raises(ValueError, match="not in the fold test"):
        validate_fold_membership(
            ["T1"], ["V1"], ["D1"], diagnostic_battery_ids=["D1", "D2"]
        )


def test_feature_shift_calculations_use_loaded_scaler_statistics() -> None:
    landmarks = _small_landmarks()
    scaler = StandardScaler().fit(
        landmarks.loc[
            landmarks["battery_id"].eq("T1"), ["feature_a", "feature_b"]
        ]
    )
    shifted = calculate_feature_shift(
        landmarks,
        scaler,
        _small_context(),
        diagnostic_battery_ids=("D1", "D2"),
    )
    d1_a = shifted.loc[
        shifted["comparison_group"].eq("D1")
        & shifted["feature_name"].eq("feature_a")
    ].iloc[0]
    assert d1_a["train_original_mean"] == pytest.approx(1.0)
    assert d1_a["train_original_std"] == pytest.approx(1.0)
    assert d1_a["group_original_mean"] == pytest.approx(4.0)
    assert d1_a["group_scaled_mean"] == pytest.approx(3.0)
    assert (
        d1_a["maximum_absolute_training_scaled_z_score"]
        == pytest.approx(3.0)
    )
    assert d1_a["fraction_outside_training_original_min_max"] == 1.0
    assert d1_a["fraction_absolute_training_scaled_z_gt_2"] == 1.0
    assert d1_a["fraction_absolute_training_scaled_z_gt_3"] == 0.0


def test_existing_scaler_is_verified_as_training_only(
    real_artifacts: dict[str, object],
) -> None:
    validate_training_fitted_scaler(
        real_artifacts["scaler"],
        real_artifacts["landmarks"],
        real_artifacts["context"],
    )
    altered = copy.deepcopy(real_artifacts["scaler"])
    altered.mean_ = altered.mean_.copy()
    altered.mean_[0] += 0.01
    with pytest.raises(ValueError, match="training-only mean"):
        validate_training_fitted_scaler(
            altered,
            real_artifacts["landmarks"],
            real_artifacts["context"],
        )


def test_diagnostic_inference_never_fits_scaler(
    real_artifacts: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_fit(*args: object, **kwargs: object) -> None:
        raise AssertionError("diagnostics must not fit a scaler")

    monkeypatch.setattr(StandardScaler, "fit", fail_fit)
    diagnostic_landmarks = real_artifacts["landmarks"].loc[
        real_artifacts["landmarks"]["battery_id"].isin(DIAGNOSTIC_BATTERIES)
    ]
    regenerated = regenerate_predictions(
        diagnostic_landmarks,
        real_artifacts["scaler"],
        real_artifacts["checkpoint"],
        real_artifacts["context"],
    )
    assert len(regenerated.predictions) == 7


def test_nearest_comparator_selection_cannot_use_outcomes() -> None:
    landmarks = _small_landmarks()
    scaler = StandardScaler().fit(
        landmarks.loc[
            landmarks["battery_id"].eq("T1"), ["feature_a", "feature_b"]
        ]
    )
    summaries = calculate_causal_summary_vectors(
        landmarks, scaler, ("feature_a", "feature_b")
    )
    first = select_nearest_feature_comparators(
        "D1",
        summaries,
        ["T1", "V1"],
        feature_names=("feature_a", "feature_b"),
    )
    outcomes = {"T1": True, "V1": False}
    outcomes.update({"T1": False, "V1": True})
    second = select_nearest_feature_comparators(
        "D1",
        summaries,
        ["T1", "V1"],
        feature_names=("feature_a", "feature_b"),
    )
    pd.testing.assert_frame_equal(first, second)
    contaminated = summaries.assign(event_observed=False)
    with pytest.raises(ValueError, match="must not contain outcomes"):
        select_nearest_feature_comparators(
            "D1",
            contaminated,
            ["T1", "V1"],
            feature_names=("feature_a", "feature_b"),
        )
    assert "event_observed" not in inspect.signature(
        select_nearest_feature_comparators
    ).parameters


def test_landmark_error_calculation_and_censored_actual_rul() -> None:
    landmarks = pd.DataFrame(
        {
            "battery_id": ["E1", "C1"],
            "prediction_cycle": [5, 5],
            "event_cycle": [15, pd.NA],
            "event_observed": [True, False],
            "remaining_observed_duration": [10, 12],
            "sample_weight": [1.0, 1.0],
        }
    )
    predictions = pd.DataFrame(
        {
            "battery_id": ["E1", "C1"],
            "prediction_cycle": [5, 5],
            "fold_number": [4, 4],
            "predicted_restricted_expected_rul": [13.0, 20.0],
            "predicted_median_rul": [12, 20],
            **{
                f"event_probability_{horizon}": [0.2, 0.1]
                for horizon in (10, 20, 50, 100, 200)
            },
        }
    )
    result = calculate_landmark_errors(landmarks, predictions)
    event = result.loc[result["battery_id"].eq("E1")].iloc[0]
    censored = result.loc[result["battery_id"].eq("C1")].iloc[0]
    assert event["actual_remaining_duration"] == 10
    assert event["expected_rul_error"] == 3
    assert event["median_rul_error"] == 2
    assert event["predicted_expected_eol_cycle"] == 18
    assert pd.isna(censored["actual_remaining_duration"])
    assert pd.isna(censored["expected_rul_error"])
    assert pd.isna(censored["median_rul_error"])


def test_checkpoint_reconstruction_matches_metadata(
    real_artifacts: dict[str, object],
) -> None:
    model = reconstruct_model(
        real_artifacts["checkpoint"], real_artifacts["context"]
    )
    assert model.hidden_layers == (32, 16)
    assert model.dropout == pytest.approx(0.2)
    assert model_parameter_count(model) == 1252
    incompatible = replace(real_artifacts["context"], parameter_count=1251)
    with pytest.raises(ValueError, match="parameter count"):
        reconstruct_model(real_artifacts["checkpoint"], incompatible)


def test_regenerated_predictions_match_stored_predictions(
    real_artifacts: dict[str, object],
) -> None:
    landmarks = (
        real_artifacts["landmarks"]
        .loc[
            real_artifacts["landmarks"]["battery_id"].isin(
                DIAGNOSTIC_BATTERIES
            )
        ]
        .sort_values(["battery_id", "prediction_cycle"])
    )
    stored = (
        real_artifacts["predictions"]
        .loc[
            real_artifacts["predictions"]["fold_number"].eq(4)
            & real_artifacts["predictions"]["battery_id"].isin(
                DIAGNOSTIC_BATTERIES
            )
        ]
        .sort_values(["battery_id", "prediction_cycle"])
    )
    regenerated = regenerate_predictions(
        landmarks,
        real_artifacts["scaler"],
        real_artifacts["checkpoint"],
        real_artifacts["context"],
    )
    _, maximum = compare_regenerated_to_stored(
        stored, regenerated.predictions, tolerance=1e-6
    )
    assert maximum <= 6e-8


def test_output_calculations_are_deterministic(
    real_artifacts: dict[str, object],
) -> None:
    first_shift = calculate_feature_shift(
        real_artifacts["landmarks"],
        real_artifacts["scaler"],
        real_artifacts["context"],
    )
    second_shift = calculate_feature_shift(
        real_artifacts["landmarks"],
        real_artifacts["scaler"],
        real_artifacts["context"],
    )
    pd.testing.assert_frame_equal(first_shift, second_shift)
    first_comparators = build_comparator_table(
        real_artifacts["landmarks"],
        real_artifacts["metadata"],
        real_artifacts["scaler"],
        real_artifacts["context"],
    )
    second_comparators = build_comparator_table(
        real_artifacts["landmarks"],
        real_artifacts["metadata"],
        real_artifacts["scaler"],
        real_artifacts["context"],
    )
    pd.testing.assert_frame_equal(first_comparators, second_comparators)


def test_landmark_diagnostic_preserves_stored_target_labels(
    real_artifacts: dict[str, object],
) -> None:
    landmarks = (
        real_artifacts["landmarks"]
        .loc[
            real_artifacts["landmarks"]["battery_id"].isin(
                DIAGNOSTIC_BATTERIES
            )
        ]
        .sort_values(["battery_id", "prediction_cycle"])
    )
    predictions = real_artifacts["predictions"].loc[
        real_artifacts["predictions"]["fold_number"].eq(4)
        & real_artifacts["predictions"]["battery_id"].isin(
            DIAGNOSTIC_BATTERIES
        )
    ]
    diagnostic = calculate_landmark_errors(landmarks, predictions)
    expected = landmarks.loc[
        :, [
            "battery_id",
            "prediction_cycle",
            "event_cycle",
            "event_observed",
        ]
    ].reset_index(drop=True)
    actual = diagnostic.loc[
        :, [
            "battery_id",
            "prediction_cycle",
            "event_cycle",
            "event_observed",
        ]
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
    )


def test_target_quality_rules_are_evidence_based_and_null_safe() -> None:
    classification, rationale = classify_target_quality(
        {
            "persistent_event_confirmed": True,
            "cohort_event_cycle": 21,
            "independent_audit_event_cycle": 22,
            "event_cycle_difference": 1,
            "baseline_relative_difference": 0.0,
            "event_cycle_has_bad_flags": True,
            "software_crash_termination": False,
            "first_crossing_before_model_entry": False,
            "first_crossing_persistently_confirmed": True,
            "audit_policy_disagreement": True,
        }
    )
    assert classification == "target is supported but unusual"
    assert "one cycle" in rationale
    assert "B0045" not in rationale

    classification, rationale = classify_target_quality(
        {
            "persistent_event_confirmed": True,
            "cohort_event_cycle": 14,
            "independent_audit_event_cycle": 11,
            "event_cycle_difference": 3,
            "baseline_relative_difference": None,
        }
    )
    assert classification == "target requires manual review"
    assert "more than one cycle" in rationale


def test_current_diagnostic_batteries_keep_expected_evidence_classes() -> None:
    evidence = inspect_target_evidence(
        DIAGNOSTIC_BATTERIES,
        pd.read_parquet(
            PROJECT_ROOT / "data/quality/survival_cohort_audit.parquet"
        ),
        pd.read_parquet(
            PROJECT_ROOT / "data/quality/eol_event_quality_audit.parquet"
        ),
        pd.read_parquet(
            PROJECT_ROOT / "data/quality/eol_event_quality_candidates.parquet"
        ),
        pd.read_parquet(
            PROJECT_ROOT / "data/cleaned/discharge_cycles_health.parquet"
        ),
    ).set_index("battery_id")

    assert evidence.loc[
        "B0045", "target_quality_classification"
    ] == "target is supported but unusual"
    assert evidence.loc[
        "B0051", "target_quality_classification"
    ] == "target requires manual review"
    assert evidence["persistent_event_confirmed"].all()
    assert evidence.loc["B0045", "event_cycle_difference"] == 1
    assert evidence.loc["B0051", "baseline_relative_difference"] > 0.05


def test_survival_artifact_invariance_gate_fails_on_feature_change(
    real_artifacts: dict[str, object],
) -> None:
    cohort = pd.read_parquet(
        PROJECT_ROOT / "data/quality/survival_cohort_audit.parquet"
    )
    landmarks = real_artifacts["landmarks"]
    assert_survival_artifact_invariants(
        cohort,
        cohort.copy(),
        landmarks,
        landmarks.copy(),
    )

    changed = landmarks.copy()
    changed.loc[changed.index[0], "capacity_ah"] += 1e-6
    with pytest.raises(
        ValueError, match="landmark numeric invariant failed for capacity_ah"
    ):
        assert_survival_artifact_invariants(
            cohort,
            cohort.copy(),
            landmarks,
            changed,
        )
