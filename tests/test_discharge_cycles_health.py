import pandas as pd

import pipeline.transforms.build_discharge_cycles_health as health_transform


def make_discharge_cycles(capacities: list[float | None]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "battery_id": ["BTEST"] * len(capacities),
            "discharge_cycle_number": range(1, len(capacities) + 1),
            "capacity_ah": capacities,
            "duration_seconds": [100.0] * len(capacities),
        }
    )


def test_valid_rows_still_pass_health_quality_checks() -> None:
    discharge_cycles = make_discharge_cycles([1.5] * 20)

    health, quality = health_transform.build_discharge_cycles_health(
        discharge_cycles
    )

    assert len(health) == 20
    assert "bad_capacity_missing" in health.columns
    assert not health["bad_capacity_missing"].any()
    assert quality.loc[0, "excluded_discharge_cycles"] == 0
    assert quality.loc[0, "usable_for_health_analytics"]


def test_missing_capacity_is_excluded_without_hiding_next_jump(
    monkeypatch,
) -> None:
    captured_rows: list[dict[str, object]] = []
    original_build_exclusion_reason = health_transform.build_exclusion_reason

    def capture_exclusion_reason(row: pd.Series) -> str | None:
        reason = original_build_exclusion_reason(row)
        captured_rows.append(
            {
                "discharge_cycle_number": row["discharge_cycle_number"],
                "bad_capacity_missing": row["bad_capacity_missing"],
                "bad_capacity_jump": row["bad_capacity_jump"],
                "health_exclusion_reason": reason,
            }
        )
        return reason

    monkeypatch.setattr(
        health_transform,
        "build_exclusion_reason",
        capture_exclusion_reason,
    )

    discharge_cycles = make_discharge_cycles(
        [1.0, None, 1.6] + [1.6] * 19
    )

    health, quality = health_transform.build_discharge_cycles_health(
        discharge_cycles
    )

    captured = pd.DataFrame(captured_rows).set_index(
        "discharge_cycle_number"
    )
    missing_row = captured.loc[2]
    post_missing_jump_row = captured.loc[3]

    assert missing_row["bad_capacity_missing"]
    assert not missing_row["bad_capacity_jump"]
    assert "capacity_missing" in missing_row["health_exclusion_reason"]
    assert (
        "capacity_jump_too_large"
        not in missing_row["health_exclusion_reason"]
    )

    assert post_missing_jump_row["bad_capacity_jump"]
    assert (
        "capacity_jump_too_large"
        in post_missing_jump_row["health_exclusion_reason"]
    )

    assert "bad_capacity_missing" in health.columns
    assert set(health["original_discharge_cycle_number"]) == (
        {1} | set(range(4, 23))
    )
    assert quality.loc[0, "excluded_discharge_cycles"] == 2
    assert quality.loc[0, "plausible_discharge_cycles"] == 20
    assert quality.loc[0, "usable_for_health_analytics"]
