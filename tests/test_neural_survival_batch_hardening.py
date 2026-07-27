from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pipeline.ml.survival_inference_parity as parity
from pipeline.ml.batch_neural_survival_inference import (
    EVALUATION_NOTICE,
    MODEL_SPREAD_LABEL,
    PREDICTION_REQUIRED_COLUMNS,
    PREDICTION_SOURCE,
    _validate_eligibility_output,
    _validate_prediction_output,
)
from pipeline.ml.build_survival_inference_features import (
    build_survival_inference_features,
)


def _metadata() -> pd.DataFrame:
    return pd.DataFrame({"battery_id": ["B1"], "experiment_group": ["g"], "termination_type": ["normal"], "ambient_temperature_c": [24.0], "discharge_profile_type": ["constant_current"], "discharge_current_a": [1.0], "cutoff_voltage_v": [2.7]})


def _health(capacities: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"battery_id": ["B1"] * len(capacities), "original_discharge_cycle_number": range(1, len(capacities) + 1), "capacity_ah": capacities, "avg_temperature": [20.0] * len(capacities), "voltage_drop": [0.1] * len(capacities), "duration_seconds": [100.0] * len(capacities)})


def _endpoint_history() -> pd.DataFrame:
    # Baseline is 2.0; cycle 6 crosses 1.6 and cycles 8/9 confirm it.
    return _health([2.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.7, 1.5, 1.5])


def test_confirmed_endpoint_has_no_latest_prediction_and_cycle_only_in_eligibility():
    result = build_survival_inference_features(_endpoint_history(), _metadata())
    summary = result.attrs["eligibility_summary"].iloc[0]
    assert result.empty
    assert summary.status == "endpoint_already_observed"
    assert summary.observed_degradation_warning_cycle == 6
    assert "observed_degradation_warning_cycle" not in result.columns


def test_isolated_low_and_unconfirmed_candidate_remain_predictable():
    isolated = _health([2.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.8, 1.8, 1.8])
    partial = _endpoint_history().iloc[:7].copy()
    for source in (isolated, partial):
        result = build_survival_inference_features(source, _metadata())
        assert len(result) == 1
        assert result.attrs["eligibility_summary"].status.iloc[0] == "eligible"


def test_all_landmarks_stops_at_candidate_event_and_retains_pre_event_key():
    result = build_survival_inference_features(_endpoint_history(), _metadata(), mode="all_landmarks")
    assert result.prediction_cycle.tolist() == [5]
    assert (result.prediction_cycle < 6).all()


def test_detected_endpoint_does_not_depend_on_unavailable_future_rows():
    initial = build_survival_inference_features(_endpoint_history(), _metadata())
    extended = build_survival_inference_features(pd.concat([_endpoint_history(), _health([1.4, 1.3]).assign(original_discharge_cycle_number=lambda x: x.original_discharge_cycle_number + 9)], ignore_index=True), _metadata())
    assert initial.attrs["eligibility_summary"].observed_degradation_warning_cycle.iloc[0] == 6
    assert extended.attrs["eligibility_summary"].observed_degradation_warning_cycle.iloc[0] == 6


def _prediction() -> pd.DataFrame:
    values = {"battery_id": ["B1"], "prediction_cycle": [10], "prediction_source": [PREDICTION_SOURCE], "evaluation_notice": [EVALUATION_NOTICE], "primary_policy": ["policy"], "predicted_expected_rul": [10.0], "predicted_median_rul": [10.0], "predicted_rul_q25": [5.0], "predicted_event_cycle": [20.0], "expected_rul_model_mean": [10.0], "expected_rul_model_std": [1.0], "expected_rul_model_min": [9.0], "expected_rul_model_max": [11.0], "model_spread_label": [MODEL_SPREAD_LABEL]}
    for probability, horizon in zip((0.1, 0.2, 0.3, 0.4, 0.5), (10, 20, 50, 100, 200)):
        values[f"predicted_event_probability_{horizon}"] = [probability]
    return pd.DataFrame(values).loc[:, list(PREDICTION_REQUIRED_COLUMNS)]


@pytest.mark.parametrize("column,value", [("predicted_expected_rul", -1.0), ("predicted_median_rul", np.inf), ("predicted_rul_q25", np.nan)])
def test_invalid_rul_is_rejected(column, value):
    frame = _prediction()
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        _validate_prediction_output(frame, require_nonempty=True)


def test_invalid_probability_and_event_cycle_are_rejected():
    frame = _prediction()
    frame.loc[0, "predicted_event_probability_20"] = 0.05
    with pytest.raises(ValueError, match="nondecreasing"):
        _validate_prediction_output(frame, require_nonempty=True)
    frame = _prediction()
    frame.loc[0, "predicted_event_cycle"] = 99.0
    with pytest.raises(ValueError, match="predicted_event_cycle"):
        _validate_prediction_output(frame, require_nonempty=True)


def test_latest_eligibility_reconciliation_rejects_endpoint_prediction():
    eligibility = pd.DataFrame({"battery_id": ["B1"], "status": ["endpoint_already_observed"], "reason": ["rule"], "usable_cycle_count": [9], "observed_degradation_warning_cycle": pd.array([6], dtype="Int64")})
    with pytest.raises(ValueError, match="do not reconcile"):
        _validate_eligibility_output(eligibility, _prediction(), "latest")


def test_parity_fails_when_a_training_key_is_missing(monkeypatch):
    health = _health([2.0] * 12)
    production = build_survival_inference_features(health, _metadata(), mode="all_landmarks")
    training = production.iloc[:2].copy()
    monkeypatch.setattr(parity, "build_survival_inference_features", lambda *args, **kwargs: production.iloc[1:].copy())
    with pytest.raises(ValueError, match="missing training landmark keys"):
        parity.assert_training_landmark_feature_parity(health, _metadata(), training)
