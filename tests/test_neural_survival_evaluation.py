import numpy as np
import pandas as pd
import pytest

from pipeline.ml.evaluate_neural_survival import (
    calculate_battery_metrics,
    calculate_group_comparison,
    calculate_horizon_metrics,
    horizon_targets,
    join_oof_predictions,
)


def _evaluation_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    landmark_rows = [
        {
            "battery_id": "E1",
            "prediction_cycle": 10,
            "event_observed": True,
            "remaining_observed_duration": 20,
            "sample_weight": 0.5,
            "termination_type": "capacity_threshold",
        },
        {
            "battery_id": "E1",
            "prediction_cycle": 20,
            "event_observed": True,
            "remaining_observed_duration": 10,
            "sample_weight": 0.5,
            "termination_type": "capacity_threshold",
        },
        {
            "battery_id": "E2",
            "prediction_cycle": 5,
            "event_observed": True,
            "remaining_observed_duration": 8,
            "sample_weight": 1.0,
            "termination_type": "software_crash",
        },
        {
            "battery_id": "C1",
            "prediction_cycle": 10,
            "event_observed": False,
            "remaining_observed_duration": 25,
            "sample_weight": 0.5,
            "termination_type": "capacity_threshold",
        },
        {
            "battery_id": "C1",
            "prediction_cycle": 20,
            "event_observed": False,
            "remaining_observed_duration": 5,
            "sample_weight": 0.5,
            "termination_type": "capacity_threshold",
        },
    ]
    prediction_values = {
        ("E1", 10): {
            "fold_number": 1,
            "predicted_median_rul": 20,
            "predicted_restricted_expected_rul": 15.0,
            "probabilities": (0.20, 0.50, 0.80, 0.90, 0.95),
        },
        ("E1", 20): {
            "fold_number": 1,
            "predicted_median_rul": 10,
            "predicted_restricted_expected_rul": 8.0,
            "probabilities": (0.80, 0.90, 0.95, 0.98, 0.99),
        },
        ("E2", 5): {
            "fold_number": 2,
            "predicted_median_rul": 40,
            "predicted_restricted_expected_rul": 30.0,
            "probabilities": (0.70, 0.85, 0.95, 0.98, 0.99),
        },
        ("C1", 10): {
            "fold_number": 2,
            "predicted_median_rul": 10,
            "predicted_restricted_expected_rul": 12.0,
            "probabilities": (0.10, 0.20, 0.30, 0.40, 0.50),
        },
        ("C1", 20): {
            "fold_number": 2,
            "predicted_median_rul": 8,
            "predicted_restricted_expected_rul": 14.0,
            "probabilities": (0.40, 0.50, 0.60, 0.70, 0.80),
        },
    }
    predictions: list[dict[str, object]] = []
    for landmark in landmark_rows:
        key = (
            str(landmark["battery_id"]),
            int(landmark["prediction_cycle"]),
        )
        values = prediction_values[key]
        probabilities = values["probabilities"]
        predictions.append(
            {
                "battery_id": landmark["battery_id"],
                "prediction_cycle": landmark["prediction_cycle"],
                "fold_number": values["fold_number"],
                "event_observed": landmark["event_observed"],
                "remaining_observed_duration": landmark[
                    "remaining_observed_duration"
                ],
                "predicted_median_rul": values[
                    "predicted_median_rul"
                ],
                "predicted_restricted_expected_rul": values[
                    "predicted_restricted_expected_rul"
                ],
                **{
                    f"event_probability_{horizon}": probability
                    for horizon, probability in zip(
                        (10, 20, 50, 100, 200), probabilities
                    )
                },
            }
        )
    return pd.DataFrame(landmark_rows), pd.DataFrame(predictions)


def test_one_to_one_join_uses_every_target_and_prediction_once() -> None:
    landmarks, predictions = _evaluation_inputs()
    joined = join_oof_predictions(
        landmarks, predictions.sample(frac=1.0, random_state=7)
    )

    assert len(joined) == len(landmarks)
    assert not joined.duplicated(
        ["battery_id", "prediction_cycle"]
    ).any()
    assert set(
        joined[["battery_id", "prediction_cycle"]].itertuples(
            index=False, name=None
        )
    ) == set(
        landmarks[["battery_id", "prediction_cycle"]].itertuples(
            index=False, name=None
        )
    )

    with pytest.raises(ValueError, match="join is incomplete"):
        join_oof_predictions(landmarks, predictions.iloc[:-1])


def test_duplicate_prediction_rows_are_rejected() -> None:
    landmarks, predictions = _evaluation_inputs()
    duplicate_predictions = pd.concat(
        [predictions, predictions.iloc[[0]]], ignore_index=True
    )

    with pytest.raises(ValueError, match="duplicate"):
        join_oof_predictions(landmarks, duplicate_predictions)


def test_event_rul_errors_and_eol_cycles_are_calculated() -> None:
    landmarks, predictions = _evaluation_inputs()
    joined = join_oof_predictions(landmarks, predictions)
    row = joined.loc[
        joined["battery_id"].eq("E1")
        & joined["prediction_cycle"].eq(10)
    ].iloc[0]

    assert row["actual_event_cycle"] == pytest.approx(30)
    assert row["predicted_eol_cycle_expected"] == pytest.approx(25)
    assert row["predicted_eol_cycle_median"] == pytest.approx(30)
    assert row["expected_rul_error"] == pytest.approx(-5)
    assert row["median_rul_error"] == pytest.approx(0)
    assert row["expected_rul_absolute_error"] == pytest.approx(5)
    assert row["median_rul_absolute_error"] == pytest.approx(0)
    battery_metrics = calculate_battery_metrics(joined).set_index(
        "battery_id"
    )
    assert battery_metrics.loc[
        "E1", "predicted_eol_expected_std"
    ] == pytest.approx(1.5)
    assert battery_metrics.loc[
        "E1", "predicted_eol_expected_range"
    ] == pytest.approx(3.0)
    assert battery_metrics.loc[
        "E1", "predicted_eol_median_std"
    ] == pytest.approx(0.0)
    assert battery_metrics.loc[
        "E1", "predicted_eol_median_range"
    ] == pytest.approx(0.0)


def test_censored_actual_and_errors_are_null_but_predicted_eol_is_kept() -> None:
    landmarks, predictions = _evaluation_inputs()
    joined = join_oof_predictions(landmarks, predictions)
    censored = joined.loc[joined["battery_id"].eq("C1")]
    null_columns = [
        "actual_event_cycle",
        "expected_rul_error",
        "median_rul_error",
        "expected_rul_absolute_error",
        "median_rul_absolute_error",
    ]

    assert censored[null_columns].isna().all().all()
    censored = censored.set_index("prediction_cycle")
    assert censored.loc[
        10, "predicted_eol_cycle_expected"
    ] == pytest.approx(22.0)
    assert censored.loc[
        20, "predicted_eol_cycle_expected"
    ] == pytest.approx(34.0)
    assert censored.loc[
        10, "predicted_eol_cycle_median"
    ] == pytest.approx(20.0)
    assert censored.loc[
        20, "predicted_eol_cycle_median"
    ] == pytest.approx(28.0)
    battery_metrics = calculate_battery_metrics(joined).set_index(
        "battery_id"
    )
    censored_metrics = battery_metrics.loc["C1"]
    assert pd.isna(censored_metrics["expected_rul_mae"])
    assert pd.isna(censored_metrics["median_rul_bias"])
    assert censored_metrics[
        "predicted_eol_expected_std"
    ] == pytest.approx(6.0)
    assert censored_metrics[
        "predicted_eol_expected_range"
    ] == pytest.approx(12.0)
    assert censored_metrics[
        "predicted_eol_median_std"
    ] == pytest.approx(4.0)
    assert censored_metrics[
        "predicted_eol_median_range"
    ] == pytest.approx(8.0)


def test_known_and_unknown_horizon_labels() -> None:
    landmarks, predictions = _evaluation_inputs()
    joined = join_oof_predictions(landmarks, predictions)
    target = horizon_targets(joined, 10)
    labels = {
        (
            joined.loc[index, "battery_id"],
            int(joined.loc[index, "prediction_cycle"]),
        ): target.loc[index]
        for index in joined.index
    }

    assert labels[("E1", 10)] == 0
    assert labels[("E1", 20)] == 1
    assert labels[("E2", 5)] == 1
    assert labels[("C1", 10)] == 0
    assert pd.isna(labels[("C1", 20)])

    target_50 = horizon_targets(joined, 50)
    assert target_50.loc[joined["battery_id"].eq("E1")].eq(1).all()
    assert target_50.loc[joined["battery_id"].eq("C1")].isna().all()


def test_weighted_brier_score_and_log_loss() -> None:
    landmarks, predictions = _evaluation_inputs()
    joined = join_oof_predictions(landmarks, predictions)
    metrics = calculate_horizon_metrics(joined, horizons=[10])
    actual = metrics.loc[
        metrics["evaluation_group"].eq("all_batteries")
    ].iloc[0]
    target = horizon_targets(joined, 10)
    known = target.notna()
    probability = joined.loc[known, "event_probability_10"].to_numpy(
        dtype=float
    )
    labels = target.loc[known].to_numpy(dtype=float)
    weights = joined.loc[known, "sample_weight"].to_numpy(dtype=float)
    normalized = weights / weights.sum()
    expected_brier = np.sum(
        normalized * np.square(probability - labels)
    )
    expected_log_loss = -np.sum(
        normalized
        * (
            labels * np.log(probability)
            + (1 - labels) * np.log(1 - probability)
        )
    )

    assert actual["weighted_brier_score"] == pytest.approx(
        expected_brier
    )
    assert actual["weighted_binary_log_loss"] == pytest.approx(
        expected_log_loss
    )
    assert actual["known_row_count"] == 4
    assert actual["positive_event_count"] == 2


def test_trajectory_consistency_counts_strict_decreases() -> None:
    landmarks, predictions = _evaluation_inputs()
    joined = join_oof_predictions(landmarks, predictions)
    metrics = calculate_battery_metrics(joined).set_index("battery_id")

    assert metrics.loc[
        "E1", "expected_rul_decrease_fraction"
    ] == pytest.approx(1.0)
    assert metrics.loc[
        "E1", "median_rul_decrease_fraction"
    ] == pytest.approx(1.0)
    assert metrics.loc[
        "C1", "expected_rul_decrease_fraction"
    ] == pytest.approx(0.0)
    assert metrics.loc[
        "C1", "median_rul_decrease_fraction"
    ] == pytest.approx(1.0)
    assert metrics.loc[
        "C1", "trajectory_consistency_fraction"
    ] == pytest.approx(0.5)
    assert metrics.loc[
        "C1", "rul_decrease_fraction"
    ] == pytest.approx(0.5)
    assert metrics.loc[
        "C1", "trajectory_consistency_fraction"
    ] == metrics.loc["C1", "rul_decrease_fraction"]


def test_crash_group_exclusion_changes_only_the_requested_group() -> None:
    landmarks, predictions = _evaluation_inputs()
    joined = join_oof_predictions(landmarks, predictions)
    battery_metrics = calculate_battery_metrics(joined)
    horizon_metrics = calculate_horizon_metrics(joined, horizons=[10])
    comparison = calculate_group_comparison(
        joined, battery_metrics, horizon_metrics
    ).set_index("evaluation_group")
    horizon_by_group = horizon_metrics.set_index("evaluation_group")

    assert comparison.loc["all_batteries", "battery_count"] == 3
    assert (
        comparison.loc[
            "excluding_software_crash", "battery_count"
        ]
        == 2
    )
    assert comparison.loc["all_batteries", "event_battery_count"] == 2
    assert (
        comparison.loc[
            "excluding_software_crash", "event_battery_count"
        ]
        == 1
    )
    assert horizon_by_group.loc[
        "all_batteries", "known_row_count"
    ] == (
        horizon_by_group.loc[
            "excluding_software_crash", "known_row_count"
        ]
        + 1
    )
