import numpy as np
import pandas as pd
import pytest

from pipeline.ml.build_survival_dataset import (
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    build_survival_dataset,
)


def _battery_inputs(
    battery_id: str = "BTEST",
    *,
    original_cycles: list[int] | None = None,
    capacities: list[float] | None = None,
    status: str = "right_censored",
    event_cycle: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if capacities is None:
        capacities = [2.0] * 13
    if original_cycles is None:
        original_cycles = list(range(1, len(capacities) + 1))
    assert len(original_cycles) == len(capacities)
    health = pd.DataFrame(
        {
            "battery_id": [battery_id] * len(capacities),
            "original_discharge_cycle_number": original_cycles,
            "capacity_ah": capacities,
            "avg_temperature": np.arange(len(capacities), dtype=float) + 20.0,
            "voltage_drop": np.arange(len(capacities), dtype=float) / 10 + 0.5,
            "duration_seconds": np.arange(len(capacities), dtype=float) + 100.0,
        }
    )
    model_entry = original_cycles[4]
    baseline = float(np.mean(capacities[:5]))
    observed = status == "incident_event"
    cohort = pd.DataFrame(
        {
            "battery_id": [battery_id],
            "cohort_status": [status],
            "model_entry_cycle": [model_entry],
            "early_baseline_capacity_ah": [baseline],
            "validated_event_cycle": [event_cycle if observed else None],
            "last_usable_cycle": [original_cycles[-1]],
            "event_observed": [observed],
            "endpoint_definition": [
                "relative_capacity_le_80pct_early_baseline"
            ],
            "validation_rule": ["rule_two_of_next_three"],
            "experiment_group": ["test_group"],
            "termination_type": ["capacity_threshold"],
        }
    )
    metadata = pd.DataFrame(
        {
            "battery_id": [battery_id],
            "experiment_group": ["test_group"],
            "termination_type": ["capacity_threshold"],
            "ambient_temperature_c": [25.0],
            "discharge_profile_type": ["constant_current"],
            "discharge_current_a": [2.0],
            "cutoff_voltage_v": [2.7],
        }
    )
    return health, cohort, metadata


def _event_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return _battery_inputs(
        capacities=[2.0] * 12 + [1.5, 1.4, 1.3],
        status="incident_event",
        event_cycle=13,
    )


def test_model_entry_is_the_first_possible_landmark() -> None:
    dataset = build_survival_dataset(*_event_inputs())

    assert dataset["prediction_cycle"].min() == 5
    assert dataset.iloc[0]["cycle_since_model_entry"] == 0


def test_landmark_stride_behavior() -> None:
    dataset = build_survival_dataset(*_event_inputs(), landmark_stride=5)

    assert dataset["prediction_cycle"].tolist() == [5, 10, 12]


def test_final_pre_event_landmark_is_included() -> None:
    dataset = build_survival_dataset(*_event_inputs(), landmark_stride=7)

    assert 12 in set(dataset["prediction_cycle"])


def test_final_positive_duration_pre_censor_landmark_is_included() -> None:
    dataset = build_survival_dataset(*_battery_inputs(), landmark_stride=5)

    assert dataset["prediction_cycle"].tolist() == [5, 10, 12]
    assert dataset["censor_cycle"].eq(13).all()
    assert (dataset["remaining_observed_duration"] > 0).all()


def test_no_post_event_rows_are_created() -> None:
    dataset = build_survival_dataset(*_event_inputs(), landmark_stride=1)

    assert (dataset["prediction_cycle"] < dataset["event_cycle"]).all()
    assert dataset["prediction_cycle"].max() == 12


def test_event_remaining_duration_uses_original_cycles() -> None:
    inputs = _battery_inputs(
        original_cycles=[1, 2, 4, 7, 10, 12, 15, 20, 21, 25],
        capacities=[2.0] * 10,
        status="incident_event",
        event_cycle=25,
    )
    dataset = build_survival_dataset(*inputs, landmark_stride=5)
    entry = dataset.loc[dataset["prediction_cycle"].eq(10)].iloc[0]

    assert entry["remaining_observed_duration"] == 15
    assert entry["event_observed"]


def test_censor_remaining_duration_uses_original_cycles() -> None:
    inputs = _battery_inputs(
        original_cycles=[1, 2, 4, 7, 10, 12, 15],
        capacities=[2.0] * 7,
    )
    dataset = build_survival_dataset(*inputs)
    entry = dataset.loc[dataset["prediction_cycle"].eq(10)].iloc[0]

    assert entry["censor_cycle"] == 15
    assert entry["remaining_observed_duration"] == 5
    assert not entry["event_observed"]


def test_capacity_lag_uses_only_the_prior_observation() -> None:
    inputs = _battery_inputs(capacities=[1.0, 1.1, 1.2, 1.3, 1.4, 9.0, 9.0])
    dataset = build_survival_dataset(*inputs)
    entry = dataset.loc[dataset["prediction_cycle"].eq(5)].iloc[0]

    assert entry["capacity_lag_1"] == pytest.approx(1.3)


def test_rolling_mean_is_causal() -> None:
    inputs = _battery_inputs(capacities=[1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
    dataset = build_survival_dataset(*inputs)
    entry = dataset.loc[dataset["prediction_cycle"].eq(5)].iloc[0]

    assert entry["capacity_rolling_mean_5"] == pytest.approx(3.0)


def test_capacity_slope_uses_original_cycle_numbers() -> None:
    cycles = [1, 2, 4, 7, 10, 15]
    capacities = [2.0 - 0.01 * cycle for cycle in cycles]
    dataset = build_survival_dataset(
        *_battery_inputs(
            original_cycles=cycles,
            capacities=capacities,
        )
    )
    entry = dataset.loc[dataset["prediction_cycle"].eq(10)].iloc[0]

    assert entry["capacity_slope_5"] == pytest.approx(-0.01)


def test_long_batteries_receive_smaller_per_row_weights() -> None:
    short = _battery_inputs(
        "BSHORT",
        capacities=[2.0] * 7,
    )
    long = _battery_inputs(
        "BLONG",
        capacities=[2.0] * 16,
    )
    health = pd.concat([short[0], long[0]], ignore_index=True)
    cohort = pd.concat([short[1], long[1]], ignore_index=True)
    metadata = pd.concat([short[2], long[2]], ignore_index=True)
    dataset = build_survival_dataset(health, cohort, metadata)

    weights = dataset.groupby("battery_id")["sample_weight"].first()
    assert weights["BLONG"] < weights["BSHORT"]


def test_weights_sum_to_one_per_battery() -> None:
    dataset = build_survival_dataset(*_event_inputs(), landmark_stride=2)

    assert dataset.groupby("battery_id")["sample_weight"].sum().iloc[0] == (
        pytest.approx(1.0)
    )


def test_forbidden_leakage_columns_are_absent_from_feature_list() -> None:
    assert set(FORBIDDEN_FEATURE_COLUMNS).isdisjoint(FEATURE_COLUMNS)
    dataset = build_survival_dataset(*_event_inputs())
    assert set(FORBIDDEN_FEATURE_COLUMNS).isdisjoint(dataset.columns)
