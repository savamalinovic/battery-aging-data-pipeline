import numpy as np
import pandas as pd
import pytest

from scripts.audit_eol_event_quality import (
    Endpoint,
    build_audit,
    event_position,
    plausible_baseline,
)


def test_isolated_single_low_outlier_is_rejected_by_persistent_rules() -> None:
    values = [2.0, 1.9, 1.3, 1.8, 1.7, 1.6]

    assert event_position(values, 1.4, "rule_single_crossing") == 2
    assert event_position(values, 1.4, "rule_two_of_next_three") is None
    assert event_position(values, 1.4, "rule_three_consecutive") is None


def test_true_persistent_crossing_is_accepted() -> None:
    values = [1.8, 1.7, 1.4, 1.3, 1.2]

    assert event_position(values, 1.4, "rule_two_of_next_three") == 2
    assert event_position(values, 1.4, "rule_three_consecutive") == 2


def test_two_of_next_three_allows_one_rebound() -> None:
    values = [1.8, 1.4, 1.5, 1.3, 1.2]

    assert event_position(values, 1.4, "rule_two_of_next_three") == 1


def test_three_consecutive_requires_crossing_and_next_two() -> None:
    values = [1.8, 1.4, 1.5, 1.3, 1.2, 1.1]

    assert event_position(values, 1.4, "rule_three_consecutive") == 3


def test_rolling_median_uses_trailing_three_usable_cycles() -> None:
    values = [1.8, 1.3, 1.5, 1.2]

    assert event_position(values, 1.4, "rule_rolling_median_3") == 3


def test_missing_capacity_does_not_create_or_confirm_crossing() -> None:
    values = [1.4, 1.3, 1.2]
    assert event_position(values, 1.4, "rule_three_consecutive") == 0

    raw = _cycles([1.4, np.nan, 1.3, 1.2])
    usable = raw.loc[raw["capacity_ah"].notna()]
    assert event_position(
        usable["capacity_ah"], 1.4, "rule_three_consecutive"
    ) == 0


def test_crossing_at_final_cycle_has_no_persistent_confirmation() -> None:
    values = [1.8, 1.7, 1.4]

    assert event_position(values, 1.4, "rule_single_crossing") == 2
    assert event_position(values, 1.4, "rule_two_of_next_three") is None
    assert event_position(values, 1.4, "rule_three_consecutive") is None


def test_baseline_uses_plausible_cycles_only() -> None:
    cycles = _cycles([np.nan, 0.0, 2.3, 2.0, 1.9, 1.8, 1.7, 1.6])
    cycles.loc[3, "duration_seconds"] = 0
    cycles.loc[4, "is_valid"] = False

    # Only 1.8, 1.7, and 1.6 remain, so five plausible cycles are unavailable.
    assert plausible_baseline(cycles, 0.5, 2.2) is None

    cycles = _cycles([0.0, 2.3, 2.0, 1.9, 1.8, 1.7, 1.6])
    assert plausible_baseline(cycles, 0.5, 2.2) == pytest.approx(1.8)


def test_software_crash_termination_does_not_itself_create_event() -> None:
    cycles = _cycles([2.0, 1.95, 1.9, 1.85, 1.8])
    quality = pd.DataFrame(
        {
            "battery_id": ["BTEST"],
            "plausible_discharge_cycles": [5],
            "usable_for_health_analytics": [False],
        }
    )
    metadata = pd.DataFrame(
        {
            "battery_id": ["BTEST"],
            "experiment_group": ["test"],
            "termination_type": ["software_crash"],
            "cutoff_voltage_v": [2.7],
            "stated_stop_capacity_ah": [np.nan],
        }
    )

    audit, _ = build_audit(cycles, quality, metadata)
    fixed_14 = audit.loc[
        audit["endpoint_definition"].eq("fixed_capacity_le_1_4_ah")
    ]

    assert not fixed_14["event_observed"].any()
    assert fixed_14["censored"].all()
    assert set(fixed_14["censoring_mechanism"]) == {"software_crash"}


def test_relative_endpoint_requires_five_cycle_baseline() -> None:
    endpoint = Endpoint("relative", baseline_fraction=0.7)
    assert endpoint.threshold(None) is None


def _cycles(capacities: list[float]) -> pd.DataFrame:
    count = len(capacities)
    return pd.DataFrame(
        {
            "battery_id": ["BTEST"] * count,
            "discharge_cycle_number": range(1, count + 1),
            "capacity_ah": capacities,
            "capacity_change_from_previous_ah": pd.Series(capacities).diff(),
            "duration_seconds": [100.0] * count,
            "voltage_drop": [1.0] * count,
            "end_voltage": [2.7] * count,
            "avg_temperature": [25.0] * count,
            "max_temperature": [30.0] * count,
            "is_valid": [True] * count,
        }
    )
