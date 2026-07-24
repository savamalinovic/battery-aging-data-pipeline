import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS
from pipeline.ml.compare_survival_baselines import (
    LINEAR_MODEL,
    MODEL_NAMES,
    NEURAL_MODEL,
    NONPARAMETRIC_MODEL,
    aggregate_comparison,
    calculate_fold_metrics,
    estimate_weighted_interval_hazards,
    expected_fold_assignment,
    fit_linear_fold,
    fit_nonparametric_fold,
    run_baseline_comparison,
    survival_from_hazards,
    validate_identical_oof_keys,
    verify_neural_fold_assignments,
)
from pipeline.ml.train_neural_survival import TrainingConfig, make_grouped_folds


def _dataset() -> pd.DataFrame:
    rows = []
    for battery_number in range(25):
        event = battery_number < 10
        battery_id = f"S{battery_number:03d}"
        for landmark in range(2):
            row = {
                "battery_id": battery_id,
                "prediction_cycle": 5 * (landmark + 1),
                "event_observed": event,
                "remaining_observed_duration": 20 + battery_number + landmark,
                "sample_weight": 0.5,
                "termination_type": (
                    "software_crash"
                    if battery_number in {0, 11}
                    else "capacity_threshold"
                ),
            }
            for feature_number, feature in enumerate(FEATURE_COLUMNS):
                row[feature] = (
                    battery_number + landmark / 10 + feature_number / 100
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _neural_inputs(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    assignment = expected_fold_assignment(make_grouped_folds(dataset))
    predictions = dataset.loc[
        :,
        [
            "battery_id",
            "prediction_cycle",
            "event_observed",
            "remaining_observed_duration",
        ],
    ].copy()
    predictions["fold_number"] = predictions["battery_id"].map(assignment)
    predictions["predicted_median_rul"] = 40
    predictions["predicted_restricted_expected_rul"] = 50.0
    for horizon, probability in zip(
        (10, 20, 50, 100, 200), (0.1, 0.2, 0.5, 0.8, 0.95), strict=True
    ):
        predictions[f"event_probability_{horizon}"] = probability
    fold_metrics = pd.DataFrame(
        {
            "fold_number": range(1, 6),
            "weighted_test_nll": [1.0, 1.1, 1.2, 1.3, 1.4],
        }
    )
    return predictions, fold_metrics


def test_weighted_hazard_estimation() -> None:
    hazards = estimate_weighted_interval_hazards(
        [5, 5, 15], [True, False, True], [1.0, 3.0, 2.0]
    )
    assert hazards[0] == pytest.approx(1.0 / 6.0)
    assert hazards[1] == pytest.approx(1.0 - 1e-7)


def test_censored_rows_contribute_to_risk_not_event_counts() -> None:
    hazards = estimate_weighted_interval_hazards(
        [15, 15], [True, False], [2.0, 2.0]
    )
    assert hazards[0] == pytest.approx(1e-7)
    assert hazards[1] == pytest.approx(0.5)


def test_zero_event_intervals_are_stable() -> None:
    hazards = estimate_weighted_interval_hazards(
        [5, 25], [False, False], [1.0, 1.0]
    )
    assert np.isfinite(hazards).all()
    assert np.all(hazards == pytest.approx(1e-7))


def test_survival_curves_are_bounded_and_non_increasing() -> None:
    survival = survival_from_hazards(np.linspace(0.01, 0.2, 20))
    assert ((0 <= survival) & (survival <= 1)).all()
    assert np.all(np.diff(survival) <= 0)


def test_nonparametric_fit_uses_training_rows_only() -> None:
    dataset = _dataset()
    fold = make_grouped_folds(dataset)[0]
    train = dataset.loc[dataset["battery_id"].isin(fold.train_battery_ids)]
    test = dataset.loc[dataset["battery_id"].isin(fold.test_battery_ids)]
    _, _, hazards = fit_nonparametric_fold(train, test, fold_number=1)
    changed_test = test.assign(
        remaining_observed_duration=200, event_observed=True
    )
    _, _, changed_hazards = fit_nonparametric_fold(
        train, changed_test, fold_number=1
    )
    assert np.array_equal(hazards, changed_hazards)


def test_linear_scaler_and_stopping_splits_exclude_test_batteries() -> None:
    dataset = _dataset()
    fold = make_grouped_folds(dataset)[0]
    changed = dataset.copy()
    test_mask = changed["battery_id"].isin(fold.test_battery_ids)
    changed.loc[test_mask, FEATURE_COLUMNS] = (
        changed.loc[test_mask, FEATURE_COLUMNS] + 100_000
    )
    config = TrainingConfig(maximum_epochs=2, early_stopping_patience=1)
    original, details_original = fit_linear_fold(dataset, fold, config=config)
    shifted, details_shifted = fit_linear_fold(changed, fold, config=config)
    # Test predictions change because test features changed, but neither the
    # fitted epoch nor validation loss can respond to test-only values.
    assert details_original["best_epoch"] == details_shifted["best_epoch"]
    assert details_original["best_validation_nll"] == pytest.approx(
        details_shifted["best_validation_nll"]
    )
    assert not np.allclose(
        original["predicted_restricted_expected_rul"],
        shifted["predicted_restricted_expected_rul"],
    )


def test_exact_grouped_fold_reuse() -> None:
    dataset = _dataset()
    predictions, _ = _neural_inputs(dataset)
    folds = make_grouped_folds(dataset)
    verify_neural_fold_assignments(predictions, folds)
    invalid = predictions.copy()
    invalid.loc[invalid["battery_id"].eq("S000"), "fold_number"] = 99
    with pytest.raises(ValueError, match="expected grouped folds"):
        verify_neural_fold_assignments(invalid, folds)


def test_oof_key_validation_rejects_duplicates_and_missing_keys() -> None:
    dataset = _dataset()
    predictions, _ = _neural_inputs(dataset)
    frames = {
        model: predictions.assign(model=model).copy() for model in MODEL_NAMES
    }
    validate_identical_oof_keys(dataset, frames)
    frames[LINEAR_MODEL] = pd.concat(
        [frames[LINEAR_MODEL], frames[LINEAR_MODEL].iloc[[0]]],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="duplicate OOF keys"):
        validate_identical_oof_keys(dataset, frames)


def test_metric_calculations_are_weighted_and_event_only() -> None:
    predictions = pd.DataFrame(
        {
            "battery_id": ["E", "C"],
            "prediction_cycle": [5, 5],
            "fold_number": [1, 1],
            "event_observed": [True, False],
            "remaining_observed_duration": [20, 20],
            "predicted_restricted_expected_rul": [30.0, 200.0],
            "predicted_median_rul": [10.0, 200.0],
            "event_probability_10": [0.2, 0.2],
            "event_probability_20": [0.8, 0.8],
            "event_probability_50": [0.8, 0.8],
            "event_probability_100": [0.8, 0.8],
            "event_probability_200": [0.8, 0.8],
        }
    )
    landmarks = pd.DataFrame(
        {
            "battery_id": ["E", "C"],
            "prediction_cycle": [5, 5],
            "termination_type": ["capacity_threshold", "capacity_threshold"],
            "sample_weight": [1.0, 1.0],
        }
    )
    rows = pd.DataFrame(
        calculate_fold_metrics(
            predictions,
            landmarks,
            model=NONPARAMETRIC_MODEL,
            fold_number=1,
            evaluation_group="all_batteries",
            weighted_test_nll=2.5,
        )
    )
    metric = rows.set_index(["metric", "horizon_cycles"])["value"]
    assert metric.loc[("event_landmark_expected_rul_mae", np.nan)] == pytest.approx(10)
    assert metric.loc[("event_landmark_expected_rul_bias", np.nan)] == pytest.approx(10)
    assert metric.loc[("event_landmark_median_rul_bias", np.nan)] == pytest.approx(-10)
    # At horizon 20, the event row is positive and the censored-at-20 row is
    # unknown, so the known-status Brier score is (0.8 - 1)^2.
    assert metric.loc[("known_status_brier_score", 20)] == pytest.approx(0.04)


def test_fold_aggregation_uses_sample_standard_deviation() -> None:
    rows = pd.DataFrame(
        [
            {
                "model": NONPARAMETRIC_MODEL,
                "evaluation_group": "all_batteries",
                "statistic": "fold",
                "fold_number": 1,
                "metric": "weighted_test_nll",
                "horizon_cycles": None,
                "value": 1.0,
                "metric_scope": "exploratory",
            },
            {
                "model": NONPARAMETRIC_MODEL,
                "evaluation_group": "all_batteries",
                "statistic": "fold",
                "fold_number": 2,
                "metric": "weighted_test_nll",
                "horizon_cycles": None,
                "value": 3.0,
                "metric_scope": "exploratory",
            },
        ]
    )
    result = aggregate_comparison(rows)
    summary = result.set_index("statistic")["value"]
    assert summary.loc["fold_mean"] == pytest.approx(2.0)
    assert summary.loc["fold_sample_sd"] == pytest.approx(np.sqrt(2.0))


def test_repeated_execution_is_deterministic() -> None:
    dataset = _dataset()
    neural, neural_metrics = _neural_inputs(dataset)
    config = TrainingConfig(maximum_epochs=2, early_stopping_patience=1)
    first = run_baseline_comparison(
        dataset, neural, neural_metrics, linear_config=config
    )
    second = run_baseline_comparison(
        dataset, neural, neural_metrics, linear_config=config
    )
    pdt.assert_frame_equal(first.oof_predictions, second.oof_predictions)
    pdt.assert_frame_equal(
        first.baseline_fold_metrics, second.baseline_fold_metrics
    )
    pdt.assert_frame_equal(first.model_comparison, second.model_comparison)
