"""Build a causal landmark dataset from the audited survival cohort."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pipeline.ml.survival_cycle_eligibility import (
    apply_ml_cycle_eligibility_policy,
)


ELIGIBLE_STATUSES = ("incident_event", "right_censored")
ENDPOINT_DEFINITION = "relative_capacity_le_80pct_early_baseline"
VALIDATION_RULE = "rule_two_of_next_three"
DEFAULT_LANDMARK_STRIDE = 5
ROLLING_WINDOW = 5

FEATURE_COLUMNS = (
    "cycle_since_model_entry",
    "capacity_ah",
    "early_baseline_capacity_ah",
    "relative_capacity",
    "capacity_lag_1",
    "capacity_rolling_mean_5",
    "capacity_rolling_std_5",
    "capacity_slope_5",
    "avg_temperature_rolling_mean_5",
    "voltage_drop_rolling_mean_5",
    "duration_rolling_mean_5",
)

FORBIDDEN_FEATURE_COLUMNS = (
    "reference_capacity_ah",
    "soh",
    "eol_flag",
    "life_stage",
    "rul_cycles_actual",
    "capacity_fade_from_initial_percent",
)

PROTOCOL_COLUMNS = (
    "experiment_group",
    "termination_type",
    "ambient_temperature_c",
    "discharge_profile_type",
    "discharge_current_a",
    "cutoff_voltage_v",
)

TARGET_COLUMNS = (
    "prediction_cycle",
    "event_cycle",
    "censor_cycle",
    "remaining_observed_duration",
    "event_observed",
    "endpoint_definition",
    "validation_rule",
)

OUTPUT_COLUMNS = (
    "battery_id",
    *PROTOCOL_COLUMNS,
    *TARGET_COLUMNS,
    *FEATURE_COLUMNS,
    "landmark_count_for_battery",
    "sample_weight",
)

HEALTH_REQUIRED_COLUMNS = {
    "battery_id",
    "original_discharge_cycle_number",
    "capacity_ah",
    "avg_temperature",
    "voltage_drop",
    "duration_seconds",
}

COHORT_REQUIRED_COLUMNS = {
    "battery_id",
    "cohort_status",
    "model_entry_cycle",
    "early_baseline_capacity_ah",
    "validated_event_cycle",
    "last_usable_cycle",
    "event_observed",
    "endpoint_definition",
    "validation_rule",
}

METADATA_REQUIRED_COLUMNS = {"battery_id", *PROTOCOL_COLUMNS}


def _require_columns(
    frame: pd.DataFrame, required: set[str], source_name: str
) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: {', '.join(missing)}"
        )


def _assert_unique_batteries(frame: pd.DataFrame, source_name: str) -> None:
    duplicates = sorted(
        frame.loc[frame["battery_id"].duplicated(), "battery_id"]
        .astype(str)
        .unique()
    )
    if duplicates:
        raise ValueError(
            f"{source_name} has duplicate battery IDs: "
            + ", ".join(duplicates)
        )


def _capacity_slopes(
    cycles: pd.Series,
    capacities: pd.Series,
    window: int = ROLLING_WINDOW,
) -> pd.Series:
    """Return trailing OLS slopes against original cycle numbers."""
    cycle_values = pd.to_numeric(cycles, errors="raise").to_numpy(dtype=float)
    capacity_values = pd.to_numeric(
        capacities, errors="coerce"
    ).to_numpy(dtype=float)
    slopes = np.full(len(capacity_values), np.nan, dtype=float)
    for position in range(len(capacity_values)):
        start = max(0, position - window + 1)
        x = cycle_values[start : position + 1]
        y = capacity_values[start : position + 1]
        finite = np.isfinite(x) & np.isfinite(y)
        x = x[finite]
        y = y[finite]
        if len(x) < 2 or np.unique(x).size < 2:
            continue
        slopes[position] = float(np.polyfit(x, y, 1)[0])
    return pd.Series(slopes, index=capacities.index, dtype=float)


def calculate_causal_cycle_features(
    battery_cycles: pd.DataFrame,
    model_entry_cycle: int,
    early_baseline_capacity_ah: float,
) -> pd.DataFrame:
    """Calculate features using only each row and its trailing observations."""
    ordered = battery_cycles.sort_values(
        "original_discharge_cycle_number"
    ).reset_index(drop=True)
    result = pd.DataFrame(index=ordered.index)
    timeline = pd.to_numeric(
        ordered["original_discharge_cycle_number"], errors="raise"
    )
    capacity = pd.to_numeric(ordered["capacity_ah"], errors="coerce")

    result["prediction_cycle"] = timeline.astype("int64")
    result["cycle_since_model_entry"] = timeline - model_entry_cycle
    result["capacity_ah"] = capacity
    result["early_baseline_capacity_ah"] = early_baseline_capacity_ah
    result["relative_capacity"] = capacity / early_baseline_capacity_ah
    result["capacity_lag_1"] = capacity.shift(1)
    result["capacity_rolling_mean_5"] = capacity.rolling(
        ROLLING_WINDOW, min_periods=1
    ).mean()
    result["capacity_rolling_std_5"] = capacity.rolling(
        ROLLING_WINDOW, min_periods=2
    ).std()
    result["capacity_slope_5"] = _capacity_slopes(timeline, capacity)
    for source, output in (
        ("avg_temperature", "avg_temperature_rolling_mean_5"),
        ("voltage_drop", "voltage_drop_rolling_mean_5"),
        ("duration_seconds", "duration_rolling_mean_5"),
    ):
        values = pd.to_numeric(ordered[source], errors="coerce")
        result[output] = values.rolling(
            ROLLING_WINDOW, min_periods=1
        ).mean()
    return result


def _validate_sources(
    health_cycles: pd.DataFrame,
    cohort_audit: pd.DataFrame,
    metadata: pd.DataFrame,
    landmark_stride: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _require_columns(
        health_cycles, HEALTH_REQUIRED_COLUMNS, "discharge_cycles_health"
    )
    _require_columns(
        cohort_audit, COHORT_REQUIRED_COLUMNS, "survival_cohort_audit"
    )
    _require_columns(
        metadata, METADATA_REQUIRED_COLUMNS, "battery_experiment_metadata"
    )
    _assert_unique_batteries(cohort_audit, "survival_cohort_audit")
    _assert_unique_batteries(metadata, "battery_experiment_metadata")
    if (
        not isinstance(landmark_stride, int)
        or isinstance(landmark_stride, bool)
        or landmark_stride <= 0
    ):
        raise ValueError("landmark_stride must be a positive integer")

    eligible = cohort_audit.loc[
        cohort_audit["cohort_status"].isin(ELIGIBLE_STATUSES)
    ].copy()
    metadata_indexed = metadata.set_index("battery_id", drop=False)
    missing_metadata = sorted(
        set(eligible["battery_id"].astype(str))
        - set(metadata["battery_id"].astype(str))
    )
    if missing_metadata:
        raise ValueError(
            "Required battery metadata is missing for: "
            + ", ".join(missing_metadata)
        )

    health_ids = set(health_cycles["battery_id"].astype(str))
    missing_health = sorted(
        set(eligible["battery_id"].astype(str)) - health_ids
    )
    if missing_health:
        raise ValueError(
            "Eligible batteries are missing health cycles: "
            + ", ".join(missing_health)
        )

    for _, cohort_row in eligible.iterrows():
        battery_id = str(cohort_row["battery_id"])
        if cohort_row["endpoint_definition"] != ENDPOINT_DEFINITION:
            raise ValueError(
                f"{battery_id} has conflicting endpoint_definition"
            )
        if cohort_row["validation_rule"] != VALIDATION_RULE:
            raise ValueError(f"{battery_id} has conflicting validation_rule")
        if pd.isna(cohort_row["model_entry_cycle"]):
            raise ValueError(f"{battery_id} is missing model_entry_cycle")
        if pd.isna(cohort_row["early_baseline_capacity_ah"]):
            raise ValueError(
                f"{battery_id} is missing early_baseline_capacity_ah"
            )
        metadata_row = metadata_indexed.loc[battery_id]
        for column in ("experiment_group", "termination_type"):
            if (
                column in cohort_row
                and pd.notna(cohort_row[column])
                and cohort_row[column] != metadata_row[column]
            ):
                raise ValueError(
                    f"{battery_id} has conflicting {column} between cohort "
                    "audit and metadata"
                )
    return eligible, metadata_indexed


def _landmark_positions(
    ordered_cycles: pd.DataFrame,
    model_entry_cycle: int,
    stop_cycle: int,
    event_observed: bool,
    landmark_stride: int,
) -> list[int]:
    timeline = ordered_cycles[
        "original_discharge_cycle_number"
    ].to_numpy(dtype=int)
    entry_matches = np.flatnonzero(timeline == model_entry_cycle)
    if len(entry_matches) != 1:
        raise ValueError(
            f"Model entry cycle {model_entry_cycle} is not exactly one "
            "usable observation"
        )
    entry_position = int(entry_matches[0])
    if entry_position < 4:
        raise ValueError(
            "Model entry occurs before five usable baseline observations "
            "are available"
        )

    if event_observed:
        event_matches = np.flatnonzero(timeline == stop_cycle)
        if len(event_matches) != 1:
            raise ValueError(
                f"Event cycle {stop_cycle} is not exactly one usable "
                "observation"
            )
        final_position = int(event_matches[0]) - 1
    else:
        censor_matches = np.flatnonzero(timeline == stop_cycle)
        if len(censor_matches) != 1:
            raise ValueError(
                f"Censor cycle {stop_cycle} is not exactly one usable "
                "observation"
            )
        # A prediction at the censor cycle has zero remaining duration and
        # conflicts with the required strictly positive target. Preserve the
        # censor cycle as the target boundary and use the final usable
        # observation strictly before it as the terminal valid landmark.
        final_position = int(censor_matches[0]) - 1

    if final_position < entry_position:
        raise ValueError("No positive-duration landmark is available")
    positions = list(
        range(entry_position, final_position + 1, landmark_stride)
    )
    if final_position not in positions:
        positions.append(final_position)
    return sorted(set(positions))


def build_survival_dataset(
    health_cycles: pd.DataFrame,
    cohort_audit: pd.DataFrame,
    metadata: pd.DataFrame,
    landmark_stride: int = DEFAULT_LANDMARK_STRIDE,
) -> pd.DataFrame:
    """Build one causal prediction row per selected battery landmark."""
    health_cycles = apply_ml_cycle_eligibility_policy(health_cycles)
    eligible, metadata_indexed = _validate_sources(
        health_cycles, cohort_audit, metadata, landmark_stride
    )
    rows: list[dict[str, Any]] = []

    for _, cohort_row in eligible.sort_values("battery_id").iterrows():
        battery_id = str(cohort_row["battery_id"])
        ordered = (
            health_cycles.loc[
                health_cycles["battery_id"].astype(str).eq(battery_id)
            ]
            .sort_values("original_discharge_cycle_number")
            .reset_index(drop=True)
        )
        timeline = ordered["original_discharge_cycle_number"].astype(int)
        if timeline.duplicated().any() or not timeline.is_monotonic_increasing:
            raise ValueError(
                f"{battery_id} has a duplicate or unordered original timeline"
            )
        model_entry = int(cohort_row["model_entry_cycle"])
        baseline = float(cohort_row["early_baseline_capacity_ah"])
        last_usable = int(cohort_row["last_usable_cycle"])
        if last_usable != int(timeline.max()):
            raise ValueError(
                f"{battery_id} censor information conflicts with health cycles"
            )

        status = cohort_row["cohort_status"]
        event_observed = status == "incident_event"
        if bool(cohort_row["event_observed"]) != event_observed:
            raise ValueError(
                f"{battery_id} event flag conflicts with cohort status"
            )
        if event_observed:
            if pd.isna(cohort_row["validated_event_cycle"]):
                raise ValueError(
                    f"{battery_id} event battery is missing its event cycle"
                )
            event_cycle = int(cohort_row["validated_event_cycle"])
            censor_cycle: int | None = None
            stop_cycle = event_cycle
        else:
            if pd.notna(cohort_row["validated_event_cycle"]):
                raise ValueError(
                    f"{battery_id} censored battery has a validated event"
                )
            event_cycle = None
            censor_cycle = last_usable
            stop_cycle = censor_cycle

        feature_rows = calculate_causal_cycle_features(
            ordered, model_entry, baseline
        )
        positions = _landmark_positions(
            ordered,
            model_entry,
            stop_cycle,
            event_observed,
            landmark_stride,
        )
        metadata_row = metadata_indexed.loc[battery_id]
        for position in positions:
            features = feature_rows.iloc[position]
            prediction_cycle = int(features["prediction_cycle"])
            remaining = stop_cycle - prediction_cycle
            if remaining <= 0:
                continue
            row: dict[str, Any] = {
                "battery_id": battery_id,
                **{
                    column: metadata_row[column]
                    for column in PROTOCOL_COLUMNS
                },
                "prediction_cycle": prediction_cycle,
                "event_cycle": event_cycle,
                "censor_cycle": censor_cycle,
                "remaining_observed_duration": remaining,
                "event_observed": event_observed,
                "endpoint_definition": ENDPOINT_DEFINITION,
                "validation_rule": VALIDATION_RULE,
            }
            row.update(
                {
                    column: features[column]
                    for column in FEATURE_COLUMNS
                }
            )
            rows.append(row)

    dataset = pd.DataFrame(rows)
    if dataset.empty:
        raise ValueError("No positive-duration survival landmarks were built")
    counts = dataset.groupby("battery_id")["battery_id"].transform("size")
    dataset["landmark_count_for_battery"] = counts.astype("int64")
    dataset["sample_weight"] = 1.0 / counts
    dataset = dataset.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)
    for column in (
        "prediction_cycle",
        "event_cycle",
        "censor_cycle",
        "remaining_observed_duration",
        "cycle_since_model_entry",
        "landmark_count_for_battery",
    ):
        dataset[column] = pd.array(dataset[column], dtype="Int64")
    dataset["event_observed"] = dataset["event_observed"].astype(bool)
    validate_survival_dataset(
        dataset, health_cycles, cohort_audit, metadata
    )
    return dataset


def _expected_feature_values(
    history: pd.DataFrame,
    model_entry_cycle: int,
    baseline: float,
) -> pd.Series:
    calculated = calculate_causal_cycle_features(
        history, model_entry_cycle, baseline
    )
    return calculated.iloc[-1]


def validate_survival_dataset(
    dataset: pd.DataFrame,
    health_cycles: pd.DataFrame,
    cohort_audit: pd.DataFrame,
    metadata: pd.DataFrame,
) -> None:
    """Fail clearly on temporal leakage or cohort/target inconsistencies."""
    health_cycles = apply_ml_cycle_eligibility_policy(health_cycles)
    _require_columns(dataset, set(OUTPUT_COLUMNS), "survival dataset")
    forbidden = set(FORBIDDEN_FEATURE_COLUMNS).intersection(FEATURE_COLUMNS)
    if forbidden:
        raise ValueError(
            "Forbidden leakage columns are present in the feature list: "
            + ", ".join(sorted(forbidden))
        )
    if set(FORBIDDEN_FEATURE_COLUMNS).intersection(dataset.columns):
        raise ValueError("Forbidden leakage columns are present in the dataset")
    if (dataset["remaining_observed_duration"] <= 0).any():
        raise ValueError("Remaining observed duration must be positive")

    cohort = cohort_audit.set_index("battery_id")
    metadata_indexed = metadata.set_index("battery_id")
    for battery_id, landmarks in dataset.groupby("battery_id", sort=False):
        if battery_id not in cohort.index:
            raise ValueError(f"{battery_id} is absent from the cohort audit")
        if battery_id not in metadata_indexed.index:
            raise ValueError(f"{battery_id} is missing required metadata")
        cohort_row = cohort.loc[battery_id]
        model_entry = int(cohort_row["model_entry_cycle"])
        baseline = float(cohort_row["early_baseline_capacity_ah"])
        status = cohort_row["cohort_status"]
        event_cycle = (
            int(cohort_row["validated_event_cycle"])
            if status == "incident_event"
            else None
        )
        censor_cycle = (
            int(cohort_row["last_usable_cycle"])
            if status == "right_censored"
            else None
        )
        if (landmarks["prediction_cycle"] < model_entry).any():
            raise ValueError(f"{battery_id} has a landmark before model entry")
        if event_cycle is not None and (
            landmarks["prediction_cycle"] >= event_cycle
        ).any():
            raise ValueError(
                f"{battery_id} has a landmark at or after its event"
            )
        expected_stop = (
            event_cycle if event_cycle is not None else censor_cycle
        )
        expected_observed = event_cycle is not None
        if not landmarks["event_observed"].eq(expected_observed).all():
            raise ValueError(
                f"{battery_id} event information conflicts with cohort audit"
            )
        if event_cycle is not None:
            if (
                not landmarks["event_cycle"].eq(event_cycle).all()
                or landmarks["censor_cycle"].notna().any()
            ):
                raise ValueError(
                    f"{battery_id} event/censor cycles conflict with "
                    "cohort audit"
                )
        elif (
            landmarks["event_cycle"].notna().any()
            or not landmarks["censor_cycle"].eq(censor_cycle).all()
        ):
            raise ValueError(
                f"{battery_id} event/censor cycles conflict with cohort audit"
            )
        if (
            not landmarks["endpoint_definition"]
            .eq(cohort_row["endpoint_definition"])
            .all()
            or not landmarks["validation_rule"]
            .eq(cohort_row["validation_rule"])
            .all()
        ):
            raise ValueError(
                f"{battery_id} target definition conflicts with cohort audit"
            )
        if not (
            landmarks["remaining_observed_duration"]
            == expected_stop - landmarks["prediction_cycle"]
        ).all():
            raise ValueError(
                f"{battery_id} duration conflicts with event/censor information"
            )

        cycles = (
            health_cycles.loc[
                health_cycles["battery_id"].astype(str).eq(str(battery_id))
            ]
            .sort_values("original_discharge_cycle_number")
            .reset_index(drop=True)
        )
        for _, landmark in landmarks.iterrows():
            prediction_cycle = int(landmark["prediction_cycle"])
            history = cycles.loc[
                cycles["original_discharge_cycle_number"]
                <= prediction_cycle
            ]
            if (
                history.empty
                or int(
                    history.iloc[-1]["original_discharge_cycle_number"]
                )
                != prediction_cycle
            ):
                raise ValueError(
                    f"{battery_id} landmark is not a usable health cycle"
                )
            expected = _expected_feature_values(
                history, model_entry, baseline
            )
            for feature in FEATURE_COLUMNS:
                actual_value = landmark[feature]
                expected_value = expected[feature]
                if pd.isna(actual_value) and pd.isna(expected_value):
                    continue
                if not np.isclose(
                    float(actual_value),
                    float(expected_value),
                    rtol=1e-10,
                    atol=1e-12,
                ):
                    raise ValueError(
                        f"{battery_id} {feature} at cycle "
                        f"{prediction_cycle} uses inconsistent or future data"
                    )
        expected_landmark_count = len(landmarks)
        if not landmarks["landmark_count_for_battery"].eq(
            expected_landmark_count
        ).all():
            raise ValueError(
                f"{battery_id} landmark count is inconsistent"
            )

    weight_sums = dataset.groupby("battery_id")["sample_weight"].sum()
    if not np.allclose(weight_sums.to_numpy(dtype=float), 1.0):
        raise ValueError("Sample weights do not sum to one per battery")


def build_survival_dataset_summary(dataset: pd.DataFrame) -> pd.DataFrame:
    """Build a tidy, machine-readable summary of the landmark dataset."""
    rows: list[dict[str, Any]] = []

    def add(
        section: str,
        metric: str,
        value: float | int,
        category: str | None = None,
    ) -> None:
        rows.append(
            {
                "section": section,
                "metric": metric,
                "category": category,
                "value": value,
            }
        )

    add("overall", "total_landmark_rows", len(dataset))
    add("overall", "eligible_batteries", dataset["battery_id"].nunique())
    battery_events = dataset.groupby("battery_id")["event_observed"].first()
    add("overall", "event_batteries", int(battery_events.sum()))
    add(
        "overall",
        "censored_batteries",
        int((~battery_events).sum()),
    )
    for battery_id, count in (
        dataset.groupby("battery_id").size().sort_index().items()
    ):
        add(
            "landmarks_per_battery",
            "landmark_rows",
            int(count),
            str(battery_id),
        )
    for feature in FEATURE_COLUMNS:
        add(
            "missing_features",
            feature,
            int(dataset[feature].isna().sum()),
        )
    durations = dataset["remaining_observed_duration"].astype(float)
    for metric, value in (
        ("minimum", durations.min()),
        ("p25", durations.quantile(0.25)),
        ("median", durations.median()),
        ("mean", durations.mean()),
        ("p75", durations.quantile(0.75)),
        ("maximum", durations.max()),
    ):
        add("duration_distribution", metric, float(value))
    for group, count in dataset.groupby("experiment_group").size().items():
        add("rows_by_experiment_group", "landmark_rows", int(count), str(group))
    for termination, count in (
        dataset.groupby("termination_type").size().items()
    ):
        add(
            "rows_by_termination_type",
            "landmark_rows",
            int(count),
            str(termination),
        )
    for label, subset in (
        ("including_software_crash", dataset),
        (
            "excluding_software_crash",
            dataset.loc[
                ~dataset["termination_type"].eq("software_crash")
            ],
        ),
    ):
        events = (
            subset.groupby("battery_id")["event_observed"].first()
            if len(subset)
            else pd.Series(dtype=bool)
        )
        add(
            "software_crash_comparison",
            "landmark_rows",
            len(subset),
            label,
        )
        add(
            "software_crash_comparison",
            "eligible_batteries",
            subset["battery_id"].nunique(),
            label,
        )
        add(
            "software_crash_comparison",
            "event_batteries",
            int(events.sum()),
            label,
        )
        add(
            "software_crash_comparison",
            "censored_batteries",
            int((~events).sum()),
            label,
        )
    return pd.DataFrame(rows)
