"""Tests for the authoritative ML cycle-eligibility policy."""

import numpy as np
import pandas as pd
import pytest

from pipeline.ml.survival_cycle_eligibility import (
    ML_CYCLE_ELIGIBILITY_POLICY,
    apply_ml_cycle_eligibility_policy,
)


def test_policy_filters_invalid_and_excluded_rows_and_sorts() -> None:
    cycles = pd.DataFrame(
        {
            "battery_id": ["B2", "B1", "B1", "", "B1", "B1"],
            "original_discharge_cycle_number": [2, 3, 1, 4, 2.5, 2],
            "capacity_ah": [1.0, 2.0, 1.5, 1.0, 1.0, np.inf],
            "excluded_from_health_analytics": [
                False,
                True,
                False,
                False,
                False,
                False,
            ],
        }
    )

    usable = apply_ml_cycle_eligibility_policy(cycles)

    assert ML_CYCLE_ELIGIBILITY_POLICY == (
        "ml_health_filtered_usable_cycles_v1"
    )
    assert list(
        usable[
            ["battery_id", "original_discharge_cycle_number"]
        ].itertuples(index=False, name=None)
    ) == [("B1", 1), ("B2", 2)]


def test_policy_rejects_duplicate_usable_cycle_keys() -> None:
    cycles = pd.DataFrame(
        {
            "battery_id": ["B1", "B1"],
            "original_discharge_cycle_number": [1, 1],
            "capacity_ah": [1.0, 1.1],
        }
    )

    with pytest.raises(ValueError, match="unique battery/cycle keys"):
        apply_ml_cycle_eligibility_policy(cycles)
