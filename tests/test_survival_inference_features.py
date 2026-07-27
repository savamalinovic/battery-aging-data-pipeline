from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS, PROTOCOL_COLUMNS
from pipeline.ml.build_survival_inference_features import (
    INFERENCE_COLUMNS,
    build_survival_inference_features,
)


def metadata(ids=("B1", "B2")) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "battery_id": list(ids),
            "experiment_group": "group_a",
            "termination_type": "normal",
            "ambient_temperature_c": 24.0,
            "discharge_profile_type": "constant_current",
            "discharge_current_a": 1.0,
            "cutoff_voltage_v": 2.7,
        }
    )


def health(ids=("B1", "B2"), cycles=7) -> pd.DataFrame:
    rows = []
    for battery_id in ids:
        for cycle in range(1, cycles + 1):
            rows.append(
                {
                    "battery_id": battery_id,
                    "original_discharge_cycle_number": cycle,
                    "capacity_ah": 2.0 - cycle / 100,
                    "avg_temperature": 20.0 + cycle,
                    "voltage_drop": 0.1 * cycle,
                    "duration_seconds": 100.0 + cycle,
                    "excluded_from_health_analytics": False,
                }
            )
    return pd.DataFrame(rows)


def test_latest_has_one_row_per_eligible_battery_and_no_outcomes():
    result = build_survival_inference_features(health(), metadata())
    assert result.groupby("battery_id").size().eq(1).all()
    assert tuple(result.columns) == INFERENCE_COLUMNS
    assert not {"event_observed", "event_cycle", "actual_rul", "cohort_status"}.intersection(result.columns)
    assert result.attrs["eligibility_summary"].status.eq("eligible").all()


def test_all_landmarks_uses_entry_stride_and_final_cycle():
    result = build_survival_inference_features(health(("B1",), 12), metadata(("B1",)), mode="all_landmarks", landmark_stride=5)
    assert result.prediction_cycle.tolist() == [5, 10, 11, 12]


def test_baseline_and_model_entry_are_first_five_usable_cycles():
    source = health(("B1",), 7)
    source.loc[source.original_discharge_cycle_number.eq(2), "excluded_from_health_analytics"] = True
    result = build_survival_inference_features(source, metadata(("B1",)))
    expected = source.loc[~source.excluded_from_health_analytics].sort_values("original_discharge_cycle_number").head(5).capacity_ah.mean()
    assert result.prediction_cycle.iloc[0] == 7
    assert result.early_baseline_capacity_ah.iloc[0] == pytest.approx(expected)
    assert result.cycle_since_model_entry.iloc[0] == 1


def test_future_cycles_do_not_change_prior_causal_features():
    first = health(("B1",), 8)
    second = pd.concat([first, health(("B1",), 12).iloc[8:]], ignore_index=True)
    prior = build_survival_inference_features(first, metadata(("B1",)), mode="all_landmarks", landmark_stride=3)
    extended = build_survival_inference_features(second, metadata(("B1",)), mode="all_landmarks", landmark_stride=3)
    row_a = prior.loc[prior.prediction_cycle.eq(8), FEATURE_COLUMNS].iloc[0]
    row_b = extended.loc[extended.prediction_cycle.eq(8), FEATURE_COLUMNS].iloc[0]
    assert np.allclose(row_a.astype(float), row_b.astype(float), equal_nan=True)


def test_full_trajectory_maximum_is_not_used_as_baseline():
    source = health(("B1",), 6)
    source.loc[source.original_discharge_cycle_number.eq(6), "capacity_ah"] = 9.0
    result = build_survival_inference_features(source, metadata(("B1",)))
    assert result.early_baseline_capacity_ah.iloc[0] < 3.0


def test_health_exclusions_insufficient_baseline_and_missing_metadata_are_reported():
    source = pd.concat([health(("BAD",), 5), health(("SHORT",), 4), health(("MISSING",), 5)], ignore_index=True)
    source.loc[source.battery_id.eq("BAD"), "excluded_from_health_analytics"] = True
    result = build_survival_inference_features(source, metadata(("BAD", "SHORT")))
    summary = result.attrs["eligibility_summary"].set_index("battery_id")
    assert summary.loc["BAD", "status"] == "health_rows_present_but_all_excluded"
    assert summary.loc["SHORT", "status"] == "insufficient_usable_cycles"
    assert summary.loc["MISSING", "status"] == "missing_metadata"


def test_duplicate_usable_keys_are_rejected():
    source = health(("B1",), 5)
    source = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique battery/cycle"):
        build_survival_inference_features(source, metadata(("B1",)))


def test_required_protocol_superset_is_present():
    result = build_survival_inference_features(health(("B1",), 5), metadata(("B1",)))
    assert set(PROTOCOL_COLUMNS).issubset(result.columns)
