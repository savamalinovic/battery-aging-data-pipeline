"""Focused unit coverage for frozen neural-survival dashboard behavior."""
from __future__ import annotations

import importlib

import pandas as pd
import pytest

from dashboard.neural_survival import (
    ENSEMBLE_DIAGNOSTIC,
    OOF_EVALUATION,
    NeuralSurvivalArtifactError,
    actual_comparison,
    battery_rows,
    build_main_rul_figure,
    build_survival_curve_figure,
    load_prediction_artifact,
    predicted_event_cycle,
    validate_prediction_artifact,
    validate_survival_curve,
    warning_level,
)


def oof_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "battery_id": ["B0001", "B0001"], "prediction_cycle": [30, 10],
        "predicted_expected_rul": [40.0, 60.0], "event_probability_20": [0.25, 0.05],
        "prediction_source": ["outer_fold_oof", "outer_fold_oof"],
        "fold_number": [4, 4],
        "event_observed": [True, False], "actual_event_cycle": [70, pd.NA],
        "actual_rul": [40.0, pd.NA], "absolute_expected_rul_error": [0.0, pd.NA],
        "predicted_event_cycle_expected": [70.0, 70.0],
        "event_probability_10": [0.1, 0.02], "event_probability_50": [0.5, 0.2],
        "event_probability_100": [0.7, 0.4], "event_probability_200": [0.9, 0.8],
    })


def ensemble_frame() -> pd.DataFrame:
    frame = oof_frame().drop(columns=[
        "event_observed", "actual_event_cycle", "actual_rul", "absolute_expected_rul_error",
        "predicted_event_cycle_expected",
    ])
    frame["predicted_event_probability_20"] = frame.pop("event_probability_20")
    frame["prediction_source"] = "five_fold_ensemble_diagnostic"
    frame["predicted_event_cycle"] = frame["prediction_cycle"] + frame["predicted_expected_rul"]
    return frame


def test_oof_artifact_validation_and_exact_source_label() -> None:
    validated = validate_prediction_artifact(oof_frame(), OOF_EVALUATION)
    assert validated["prediction_source"].unique().tolist() == ["outer_fold_oof"]
    invalid = oof_frame(); invalid.loc[0, "prediction_source"] = "outer_fold_oof_extra"
    with pytest.raises(NeuralSurvivalArtifactError, match="inference source"):
        validate_prediction_artifact(invalid, OOF_EVALUATION)


def test_duplicate_and_missing_columns_are_rejected() -> None:
    duplicate = pd.concat([oof_frame(), oof_frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(NeuralSurvivalArtifactError, match="duplicate"):
        validate_prediction_artifact(duplicate, OOF_EVALUATION)
    with pytest.raises(NeuralSurvivalArtifactError, match="missing required columns"):
        validate_prediction_artifact(oof_frame().drop(columns="actual_rul"), OOF_EVALUATION)


def test_battery_filtering_uses_stable_cycle_order() -> None:
    rows = battery_rows(validate_prediction_artifact(oof_frame(), OOF_EVALUATION), "B0001")
    assert rows["prediction_cycle"].tolist() == [10, 30]


def test_observed_and_censored_actual_comparisons() -> None:
    rows = validate_prediction_artifact(oof_frame(), OOF_EVALUATION)
    assert actual_comparison(rows.iloc[0], OOF_EVALUATION) == (40.0, 0.0)
    assert actual_comparison(rows.iloc[1], OOF_EVALUATION) == (None, None)


def test_ensemble_never_exposes_actual_rul_comparison() -> None:
    row = validate_prediction_artifact(ensemble_frame(), ENSEMBLE_DIAGNOSTIC).iloc[0]
    assert actual_comparison(row, ENSEMBLE_DIAGNOSTIC) == (None, None)


def test_main_chart_actual_and_q25_trace_selection() -> None:
    rows = battery_rows(validate_prediction_artifact(oof_frame(), OOF_EVALUATION), "B0001")
    assert [trace.name for trace in build_main_rul_figure(rows, OOF_EVALUATION).data] == ["Primary expected RUL"]
    shown = build_main_rul_figure(rows, OOF_EVALUATION, show_actual_rul=True)
    assert [trace.name for trace in shown.data] == ["Primary expected RUL", "Actual RUL (observed endpoint)"]
    rows["warning_rul_q25"] = [25.0, 45.0]
    q25 = build_main_rul_figure(rows, OOF_EVALUATION, show_conservative_warning=True)
    assert q25.data[-1].name == "Conservative q25 warning RUL"
    assert q25.data[-1].line.dash == "dash"


def test_survival_curve_requires_monotonic_probabilities_and_labels_horizon() -> None:
    curve = [1 - value / 25 for value in range(20)]
    figure = build_survival_curve_figure(curve)
    assert "200-cycle" in figure.layout.title.text
    assert figure.data[0].x[-1] == 200
    with pytest.raises(NeuralSurvivalArtifactError, match="non-increasing"):
        validate_survival_curve([0.8, 0.9] + [0.7] * 18)


def test_expected_rul_event_cycle_and_warning_boundaries() -> None:
    row = oof_frame().iloc[0]
    assert predicted_event_cycle(row) == 70.0
    assert warning_level(0.0) == "Low"
    assert warning_level(0.099) == "Low"
    assert warning_level(0.10) == "Elevated"
    assert warning_level(0.249) == "Elevated"
    assert warning_level(0.25) == "High"


def test_missing_artifact_fails_clearly(tmp_path) -> None:
    with pytest.raises(NeuralSurvivalArtifactError, match="missing"):
        load_prediction_artifact(tmp_path / "missing.parquet", OOF_EVALUATION)


def test_dashboard_helper_import_has_no_training_or_streamlit_side_effect() -> None:
    module = importlib.import_module("dashboard.neural_survival")
    assert module.MODEL_HORIZON_CYCLES == 200
    assert "streamlit" not in module.__dict__
