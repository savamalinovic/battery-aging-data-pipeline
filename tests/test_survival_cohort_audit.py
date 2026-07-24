import pandas as pd
import pytest

from scripts.audit_survival_cohort import build_survival_cohort_audit


def _inputs(
    capacities: list[float],
    *,
    original_cycles: list[int] | None = None,
    health_usable: bool = True,
    termination_type: str = "capacity_threshold",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cycles = original_cycles or list(range(1, len(capacities) + 1))
    health = pd.DataFrame(
        {
            "battery_id": ["BTEST"] * len(capacities),
            "capacity_ah": capacities,
            "original_discharge_cycle_number": cycles,
        }
    )
    quality = pd.DataFrame(
        {
            "battery_id": ["BTEST"],
            "plausible_discharge_cycles": [len(capacities)],
            "usable_for_health_analytics": [health_usable],
            "health_exclusion_reason": [
                None if health_usable else "too_many_implausible_discharge_cycles"
            ],
        }
    )
    metadata = pd.DataFrame(
        {
            "battery_id": ["BTEST"],
            "experiment_group": ["test_group"],
            "termination_type": [termination_type],
        }
    )
    return health, quality, metadata


def _audit(
    capacities: list[float],
    **kwargs: object,
) -> pd.Series:
    inputs = _inputs(capacities, **kwargs)
    return build_survival_cohort_audit(*inputs).iloc[0]


def test_baseline_completes_after_five_plausible_cycles() -> None:
    row = _audit(
        [2.0, 1.9, 1.8, 1.7, 1.6, 1.5],
        original_cycles=[1, 3, 4, 7, 9, 12],
    )

    assert row["early_baseline_capacity_ah"] == pytest.approx(1.8)
    assert row["baseline_start_cycle"] == 1
    assert row["baseline_complete_cycle"] == 9
    assert row["model_entry_cycle"] == 9


def test_event_after_entry_becomes_incident_event() -> None:
    row = _audit([2.0] * 5 + [1.5, 1.4, 1.3, 1.2])

    assert row["cohort_status"] == "incident_event"
    assert row["validated_event_cycle"] == 6
    assert row["event_observed"]


def test_event_on_or_before_entry_becomes_prevalent_at_entry() -> None:
    row = _audit([2.0, 2.0, 1.0, 1.0, 1.0, 1.0])

    assert row["validated_event_cycle"] == 3
    assert row["cohort_status"] == "prevalent_at_entry"
    assert not row["event_observed"]


def test_no_event_becomes_right_censored() -> None:
    row = _audit([2.0] * 8)

    assert row["cohort_status"] == "right_censored"
    assert row["observed_duration_from_entry"] == 3
    assert not row["event_observed"]


def test_failed_health_battery_is_excluded() -> None:
    row = _audit([2.0] * 8, health_usable=False)

    assert row["cohort_status"] == "excluded_health_quality"
    assert (
        row["exclusion_reason"]
        == "too_many_implausible_discharge_cycles"
    )


def test_fewer_than_five_plausible_cycles_is_excluded() -> None:
    row = _audit([2.0] * 4)

    assert row["cohort_status"] == "excluded_insufficient_baseline"
    assert pd.isna(row["model_entry_cycle"])


def test_no_followup_after_entry_is_excluded() -> None:
    row = _audit([2.0] * 5)

    assert row["cohort_status"] == "excluded_no_followup"
    assert row["model_entry_cycle"] == 5


def test_event_duration_uses_original_cycle_numbers() -> None:
    row = _audit(
        [2.0] * 5 + [1.5, 1.4, 1.3, 1.2],
        original_cycles=[1, 2, 4, 7, 10, 20, 21, 30, 31],
    )

    assert row["model_entry_cycle"] == 10
    assert row["validated_event_cycle"] == 20
    assert row["observed_duration_from_entry"] == 10


def test_software_crash_does_not_create_an_event() -> None:
    row = _audit(
        [2.0] * 8,
        termination_type="software_crash",
    )

    assert row["cohort_status"] == "right_censored"
    assert not row["event_observed"]
    assert pd.isna(row["validated_event_cycle"])
