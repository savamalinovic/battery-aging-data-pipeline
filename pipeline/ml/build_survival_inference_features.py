"""Causal features and eligibility for frozen neural-survival inference."""

from __future__ import annotations

from typing import Final

import pandas as pd

from pipeline.ml.build_survival_dataset import (
    FEATURE_COLUMNS,
    HEALTH_REQUIRED_COLUMNS,
    PROTOCOL_COLUMNS,
    calculate_causal_cycle_features,
)
from pipeline.ml.survival_cycle_eligibility import apply_ml_cycle_eligibility_policy
from pipeline.ml.survival_event_validation import (
    RULE_TWO_OF_NEXT_THREE,
    event_position,
)


DEFAULT_LANDMARK_STRIDE: Final = 5
INFERENCE_MODES: Final = ("latest", "all_landmarks")
SUPPORTED_ELIGIBILITY_STATUSES: Final = (
    "eligible",
    "endpoint_already_observed",
    "missing_metadata",
    "metadata_without_health_rows",
    "health_rows_present_but_all_excluded",
    "insufficient_usable_cycles",
)
INFERENCE_COLUMNS: Final = (
    "battery_id", "prediction_cycle", *PROTOCOL_COLUMNS, *FEATURE_COLUMNS,
)
ELIGIBILITY_COLUMNS: Final = (
    "battery_id", "status", "reason", "usable_cycle_count",
    "observed_degradation_warning_cycle",
)


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _assert_unique_metadata(metadata: pd.DataFrame) -> None:
    duplicates = sorted(metadata.loc[metadata["battery_id"].duplicated(), "battery_id"].astype(str).unique())
    if duplicates:
        raise ValueError("battery_experiment_metadata has duplicate battery IDs: " + ", ".join(duplicates))


def _input_battery_ids(health_cycles: pd.DataFrame, metadata: pd.DataFrame) -> list[str]:
    identifiers: set[str] = set()
    for source in (health_cycles, metadata):
        values = source["battery_id"].astype("string")
        identifiers.update(str(value) for value in values.dropna() if str(value).strip())
    return sorted(identifiers)


def _landmark_positions(count: int, stride: int) -> list[int]:
    positions = list(range(4, count, stride))
    if count - 1 not in positions:
        positions.append(count - 1)
    return sorted(set(positions))


def _validate_arguments(mode: str, landmark_stride: int) -> None:
    if mode not in INFERENCE_MODES:
        raise ValueError("mode must be one of: latest, all_landmarks")
    if not isinstance(landmark_stride, int) or isinstance(landmark_stride, bool) or landmark_stride <= 0:
        raise ValueError("landmark_stride must be a positive integer")


def _endpoint_position(ordered: pd.DataFrame, baseline: float) -> int | None:
    """Return the candidate crossing position validated by two-of-next-three.

    The confirmation observations are used only to validate the candidate. The
    stored cycle is the candidate crossing cycle, exactly as the audit helper
    defines it; confirmation can occur up to three usable observations later.
    """
    return event_position(
        ordered["capacity_ah"].to_numpy(dtype=float),
        baseline * 0.80,
        RULE_TWO_OF_NEXT_THREE,
    )


def build_survival_inference_features(
    health_cycles: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    mode: str = "latest",
    landmark_stride: int = DEFAULT_LANDMARK_STRIDE,
) -> pd.DataFrame:
    """Build causal rows and attach one complete eligibility result per battery.

    Baseline is the first-five-usable-cycle mean and model entry is the fifth
    usable cycle. The endpoint detector sees only the supplied usable history.
    In latest mode a confirmed endpoint has no neural row. In all-landmarks
    mode, pre-event rows remain available but the candidate event cycle and all
    later observations are omitted.
    """
    _validate_arguments(mode, landmark_stride)
    _require_columns(health_cycles, set(HEALTH_REQUIRED_COLUMNS), "discharge_cycles_health")
    _require_columns(metadata, {"battery_id", *PROTOCOL_COLUMNS}, "battery_experiment_metadata")
    _assert_unique_metadata(metadata)
    usable = apply_ml_cycle_eligibility_policy(health_cycles)
    metadata_indexed = metadata.copy()
    metadata_indexed["battery_id"] = metadata_indexed["battery_id"].astype(str)
    metadata_indexed = metadata_indexed.set_index("battery_id", drop=False)
    raw_ids = _input_battery_ids(health_cycles, metadata)
    usable_groups = {
        identifier: group.sort_values("original_discharge_cycle_number", kind="mergesort").reset_index(drop=True)
        for identifier, group in usable.groupby("battery_id", sort=False)
    }
    health_ids = {str(value) for value in health_cycles["battery_id"].astype("string").dropna() if str(value).strip()}

    feature_rows: list[dict[str, object]] = []
    eligibility_rows: list[dict[str, object]] = []
    for battery_id in raw_ids:
        ordered = usable_groups.get(battery_id)
        usable_count = 0 if ordered is None else len(ordered)
        observed_cycle: int | None = None
        if battery_id not in metadata_indexed.index:
            status, reason = "missing_metadata", "no_required_metadata_record"
        elif battery_id not in health_ids:
            status, reason = "metadata_without_health_rows", "metadata_without_health_rows"
        elif usable_count == 0:
            status, reason = "health_rows_present_but_all_excluded", "health_rows_present_but_all_excluded"
        elif usable_count < 5:
            status, reason = "insufficient_usable_cycles", "fewer_than_five_usable_cycles"
        else:
            baseline = float(ordered.loc[:4, "capacity_ah"].mean())
            model_entry = int(ordered.loc[4, "original_discharge_cycle_number"])
            endpoint_position = _endpoint_position(ordered, baseline)
            if endpoint_position is None:
                status, reason = "eligible", "no_confirmed_endpoint_through_latest_usable_cycle"
            else:
                observed_cycle = int(ordered.loc[endpoint_position, "original_discharge_cycle_number"])
                status, reason = (
                    "endpoint_already_observed",
                    "two_of_next_three_confirmed_relative_capacity_endpoint",
                )
            calculated = calculate_causal_cycle_features(ordered, model_entry, baseline)
            if mode == "latest":
                positions = [] if endpoint_position is not None else [len(ordered) - 1]
            else:
                if endpoint_position is None:
                    positions = _landmark_positions(len(ordered) - 1, landmark_stride)
                    if len(ordered) - 1 not in positions:
                        positions.append(len(ordered) - 1)
                elif endpoint_position > 4:
                    positions = _landmark_positions(endpoint_position, landmark_stride)
                else:
                    positions = []
            metadata_row = metadata_indexed.loc[battery_id]
            for position in positions:
                feature = calculated.iloc[position]
                feature_rows.append(
                    {
                        "battery_id": battery_id,
                        "prediction_cycle": int(feature["prediction_cycle"]),
                        **{column: metadata_row[column] for column in PROTOCOL_COLUMNS},
                        **{column: feature[column] for column in FEATURE_COLUMNS},
                    }
                )
        eligibility_rows.append(
            {
                "battery_id": battery_id,
                "status": status,
                "reason": reason,
                "usable_cycle_count": usable_count,
                "observed_degradation_warning_cycle": observed_cycle,
            }
        )

    result = pd.DataFrame(feature_rows, columns=INFERENCE_COLUMNS)
    if not result.empty:
        result = result.sort_values(["battery_id", "prediction_cycle"], kind="mergesort").reset_index(drop=True)
        result["prediction_cycle"] = result["prediction_cycle"].astype("int64")
    eligibility = pd.DataFrame(eligibility_rows, columns=ELIGIBILITY_COLUMNS)
    eligibility = eligibility.sort_values("battery_id", kind="mergesort").reset_index(drop=True)
    eligibility["usable_cycle_count"] = eligibility["usable_cycle_count"].astype("int64")
    eligibility["observed_degradation_warning_cycle"] = pd.array(eligibility["observed_degradation_warning_cycle"], dtype="Int64")
    result.attrs["eligibility_summary"] = eligibility
    return result


def build_survival_inference_eligibility_summary(
    health_cycles: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    mode: str = "latest",
    landmark_stride: int = DEFAULT_LANDMARK_STRIDE,
) -> pd.DataFrame:
    return build_survival_inference_features(
        health_cycles, metadata, mode=mode, landmark_stride=landmark_stride
    ).attrs["eligibility_summary"]
