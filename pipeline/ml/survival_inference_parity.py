"""Strict historical feature-parity checks for production inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS, PROTOCOL_COLUMNS
from pipeline.ml.build_survival_inference_features import INFERENCE_COLUMNS, build_survival_inference_features


def _key_set(frame: pd.DataFrame) -> set[tuple[str, int]]:
    return {(str(row.battery_id), int(row.prediction_cycle)) for row in frame.loc[:, ["battery_id", "prediction_cycle"]].itertuples(index=False)}


def assert_training_landmark_feature_parity(
    health_cycles: pd.DataFrame,
    metadata: pd.DataFrame,
    training_landmarks: pd.DataFrame,
    *,
    landmark_stride: int = 5,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> None:
    """Require every training landmark key and compare feature values strictly.

    Extra production keys are permitted only if they are the final currently
    available usable cycle for their battery. This documents the expected
    all-landmarks difference for censored/current trajectories.
    """
    forbidden = {"event_observed", "event_cycle", "censor_cycle", "remaining_observed_duration", "actual_rul", "rul_cycles_actual", "validated_event_cycle", "cohort_status"}
    if forbidden.intersection(INFERENCE_COLUMNS):
        raise ValueError("production inference schema contains outcome columns")
    required = {"battery_id", "prediction_cycle", *PROTOCOL_COLUMNS, *FEATURE_COLUMNS}
    missing = sorted(required.difference(training_landmarks.columns))
    if missing:
        raise ValueError("survival_landmark_dataset is missing: " + ", ".join(missing))
    production = build_survival_inference_features(health_cycles, metadata, mode="all_landmarks", landmark_stride=landmark_stride)
    left = production.loc[:, list(INFERENCE_COLUMNS)]
    right = training_landmarks.loc[:, list(INFERENCE_COLUMNS)]
    for label, frame in (("inference features", left), ("training landmarks", right)):
        if frame.duplicated(["battery_id", "prediction_cycle"]).any():
            raise ValueError(f"{label} contains duplicate battery/cycle keys")
    production_keys, training_keys = _key_set(left), _key_set(right)
    missing_keys = sorted(training_keys - production_keys)
    if missing_keys:
        examples = ", ".join(f"{battery}/{cycle}" for battery, cycle in missing_keys[:5])
        raise ValueError(f"production all_landmarks is missing training landmark keys: {examples}")
    extra_keys = production_keys - training_keys
    final_cycles = left.groupby("battery_id")["prediction_cycle"].max().to_dict()
    invalid_extras = sorted((battery, cycle) for battery, cycle in extra_keys if cycle != int(final_cycles[battery]))
    if invalid_extras:
        examples = ", ".join(f"{battery}/{cycle}" for battery, cycle in invalid_extras[:5])
        raise ValueError(f"production contains undocumented nonterminal extra landmark keys: {examples}")
    merged = left.merge(right, on=["battery_id", "prediction_cycle"], how="inner", suffixes=("_inference", "_training"), validate="one_to_one")
    for column in PROTOCOL_COLUMNS:
        if not merged[f"{column}_inference"].equals(merged[f"{column}_training"]):
            raise ValueError(f"historical feature parity mismatch for {column}")
    for column in FEATURE_COLUMNS:
        actual = pd.to_numeric(merged[f"{column}_inference"], errors="coerce")
        expected = pd.to_numeric(merged[f"{column}_training"], errors="coerce")
        equal = (actual.isna() & expected.isna()) | np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
        if not bool(np.all(equal)):
            raise ValueError(f"historical feature parity mismatch for {column}")
