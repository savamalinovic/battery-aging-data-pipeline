import math

import pytest

from scripts.audit_capacity_and_protocols import (
    calculate_early_baseline,
    first_crossing_cycle,
    nominal_soh,
    relative_soh,
    summarize_capacity_series,
)


def test_early_baseline_calculation_uses_first_five_valid_values() -> None:
    capacities = [None, 2.0, 1.9, 1.8, 1.7, 1.6, 0.5]

    assert calculate_early_baseline(capacities) == pytest.approx(1.8)


def test_nominal_soh_calculation_uses_two_amp_hour_reference() -> None:
    assert nominal_soh(1.4) == pytest.approx(0.7)


def test_relative_soh_calculation_uses_supplied_baseline() -> None:
    assert relative_soh(1.4, 2.0) == pytest.approx(0.7)


def test_first_1_4_amp_hour_crossing() -> None:
    capacities = [2.0, 1.8, 1.4, 1.5]

    assert first_crossing_cycle(capacities, 1.4) == 3


def test_first_1_6_amp_hour_crossing() -> None:
    capacities = [2.0, 1.7, 1.6, 1.5]

    assert first_crossing_cycle(capacities, 1.6) == 3


def test_first_relative_70_percent_crossing() -> None:
    capacities = [2.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.4]
    baseline = calculate_early_baseline(capacities)

    crossing = first_crossing_cycle(
        capacities,
        0.70,
        transform=lambda capacity: relative_soh(capacity, baseline),
    )

    assert crossing == 7


def test_missing_capacities_are_excluded_without_changing_cycle_numbers() -> None:
    capacities = [None, math.nan, 2.0, 1.9, 1.8, 1.7, 1.6]

    summary = summarize_capacity_series(capacities)

    assert summary["valid_non_null_capacity_count"] == 5
    assert summary["null_capacity_count"] == 2
    assert summary["first_valid_capacity_ah"] == pytest.approx(2.0)
    assert summary["early_baseline_capacity_ah"] == pytest.approx(1.8)
    assert summary["first_cycle_capacity_le_1_6_ah"] == 7


def test_no_crossing_is_right_censored_candidate() -> None:
    capacities = [2.0, 1.95, 1.9, 1.85, 1.8, 1.75]
    summary = summarize_capacity_series(capacities)

    assert summary["first_cycle_capacity_le_1_4_ah"] is None
    assert (
        summary[
            "first_cycle_relative_soh_early_baseline_le_0_70"
        ]
        is None
    )
