"""Authoritative cycle eligibility for survival-model timelines."""

from __future__ import annotations

import numpy as np
import pandas as pd


ML_CYCLE_ELIGIBILITY_POLICY = "ml_health_filtered_usable_cycles_v1"
RAW_EVENT_QUALITY_AUDIT_POLICY = "raw_event_quality_audit_policy"

_REQUIRED_COLUMNS = {
    "battery_id",
    "original_discharge_cycle_number",
    "capacity_ah",
}


def apply_ml_cycle_eligibility_policy(
    health_cycles: pd.DataFrame,
) -> pd.DataFrame:
    """Return the deterministic usable timeline defined by the ML policy.

    The input may be the full health table (including rows marked as excluded)
    or an already-filtered health-cycle table. Physical plausibility thresholds
    remain the responsibility of the upstream health transform.
    """
    missing = sorted(_REQUIRED_COLUMNS.difference(health_cycles.columns))
    if missing:
        raise ValueError(
            "health cycles are missing ML eligibility columns: "
            + ", ".join(missing)
        )

    result = health_cycles.copy()
    battery = result["battery_id"].astype("string")
    cycle = pd.to_numeric(
        result["original_discharge_cycle_number"], errors="coerce"
    )
    capacity = pd.to_numeric(result["capacity_ah"], errors="coerce")

    eligible = battery.notna() & battery.str.strip().ne("")
    eligible &= np.isfinite(cycle) & cycle.gt(0) & cycle.eq(np.floor(cycle))
    eligible &= np.isfinite(capacity) & capacity.gt(0)
    if "excluded_from_health_analytics" in result.columns:
        excluded = result["excluded_from_health_analytics"].fillna(False)
        eligible &= ~excluded.astype(bool)

    result = result.loc[eligible].copy()
    result["battery_id"] = battery.loc[eligible].astype(str)
    result["original_discharge_cycle_number"] = cycle.loc[eligible].astype(
        "int64"
    )
    result["capacity_ah"] = capacity.loc[eligible].astype(float)

    duplicate = result.duplicated(
        ["battery_id", "original_discharge_cycle_number"], keep=False
    )
    if duplicate.any():
        keys = (
            result.loc[
                duplicate,
                ["battery_id", "original_discharge_cycle_number"],
            ]
            .drop_duplicates()
            .sort_values(["battery_id", "original_discharge_cycle_number"])
        )
        examples = ", ".join(
            f"{row.battery_id}/{row.original_discharge_cycle_number}"
            for row in keys.head(5).itertuples(index=False)
        )
        raise ValueError(
            "ML cycle eligibility requires unique battery/cycle keys; "
            f"duplicates include: {examples}"
        )

    return result.sort_values(
        ["battery_id", "original_discharge_cycle_number"],
        kind="mergesort",
    ).reset_index(drop=True)
