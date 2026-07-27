"""Streamlit rendering for the frozen neural-survival dashboard tab."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline.ml.neural_survival_inference import (
    load_neural_survival_bundle,
    required_inference_features,
    run_neural_survival_inference,
)

from dashboard.neural_survival import (
    ENSEMBLE_DIAGNOSTIC,
    OOF_EVALUATION,
    NeuralSurvivalArtifactError,
    actual_comparison,
    battery_rows,
    build_main_rul_figure,
    build_survival_curve_figure,
    survival_curve_for_mode,
    conservative_q25,
    horizon_probabilities,
    load_prediction_artifact,
    predicted_event_cycle,
    selected_cycle_row,
    warning_level,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIRECTORY = PROJECT_ROOT / "data" / "ml"
OOF_ARTIFACT = ML_DIRECTORY / "neural_survival_oof_dashboard_predictions.parquet"
ENSEMBLE_ARTIFACT = ML_DIRECTORY / "neural_survival_ensemble_predictions.parquet"
LANDMARK_ARTIFACT = ML_DIRECTORY / "survival_landmark_dataset.parquet"
BUNDLE_DIRECTORY = PROJECT_ROOT / "models" / "neural_survival_inference_bundle"


@st.cache_data
def _cached_prediction_artifact(path: str, mode: str) -> pd.DataFrame:
    return load_prediction_artifact(Path(path), mode)


@st.cache_data
def _cached_landmarks(path: str) -> pd.DataFrame:
    artifact = Path(path)
    if not artifact.is_file():
        raise NeuralSurvivalArtifactError(f"required survival landmark artifact is missing: {artifact}")
    try:
        rows = pd.read_parquet(artifact)
    except Exception as exc:
        raise NeuralSurvivalArtifactError(f"could not read survival landmark artifact: {artifact}") from exc
    keys = ["battery_id", "prediction_cycle"]
    if not set(keys).issubset(rows.columns) or rows.duplicated(keys).any():
        raise NeuralSurvivalArtifactError("survival landmark artifact has missing or duplicate battery/cycle keys")
    return rows


@st.cache_resource
def _cached_bundle(path: str):
    # The loader checks manifest invariants and every serialized-file hash before use.
    return load_neural_survival_bundle(Path(path))


def _survival_curve_for_selection(battery_id: str, cycle: int, mode: str, selected_row: pd.Series):
    bundle = _cached_bundle(str(BUNDLE_DIRECTORY))
    landmarks = _cached_landmarks(str(LANDMARK_ARTIFACT))
    features = required_inference_features(bundle)
    required = {"battery_id", "prediction_cycle", *features}
    missing = sorted(required.difference(landmarks.columns))
    if missing:
        raise NeuralSurvivalArtifactError("survival landmark artifact is missing inference columns: " + ", ".join(missing))
    source = landmarks.loc[
        (landmarks["battery_id"].astype(str) == str(battery_id))
        & (landmarks["prediction_cycle"] == int(cycle)),
        ["battery_id", "prediction_cycle", *features],
    ]
    if len(source) != 1:
        raise NeuralSurvivalArtifactError("selected battery/cycle has no frozen-inference input row")
    # This only supplies the survival-shape visualization. Outcome comparisons above
    # remain exclusively sourced from the selected OOF artifact.
    inference_result = run_neural_survival_inference(bundle, source)
    return survival_curve_for_mode(inference_result, bundle, mode, selected_row)


def _metric(column, label: str, value: str) -> None:
    column.metric(label, value)


def show_neural_survival() -> None:
    st.header("Neural survival / degradation-warning RUL")
    st.caption(
        "Predicts time until persistent capacity decline to at most 80% of the early baseline "
        "(two-of-next-three validation). This is a degradation warning, not final NASA battery EOL."
    )
    mode = st.radio("Prediction source", (OOF_EVALUATION, ENSEMBLE_DIAGNOSTIC), horizontal=True)
    artifact_path = OOF_ARTIFACT if mode == OOF_EVALUATION else ENSEMBLE_ARTIFACT
    try:
        predictions = _cached_prediction_artifact(str(artifact_path), mode)
    except Exception as exc:
        st.error(f"Neural-survival dashboard unavailable: {exc}")
        return

    if mode == OOF_EVALUATION:
        st.info("OOF evaluation is the honest view: each battery was predicted by a fold that did not train on it.")
    else:
        st.warning("Ensemble diagnostic only: do not use this view for OOF or test accuracy. Actual-RUL comparisons are disabled.")

    batteries = sorted(predictions["battery_id"].astype(str).unique())
    if not batteries:
        st.error("Neural-survival dashboard unavailable: the prediction artifact has no batteries.")
        return
    battery_id = st.selectbox("Battery", batteries)
    rows = battery_rows(predictions, battery_id)
    cycles = rows["prediction_cycle"].tolist()
    cycle = st.select_slider("Prediction cycle for survival curve", options=cycles, value=cycles[-1])
    row = selected_cycle_row(rows, cycle)
    observed = mode == OOF_EVALUATION and bool(row.get("event_observed", False))
    if mode == OOF_EVALUATION and not observed:
        st.caption("This battery/cycle is right-censored: its exact degradation-warning event cycle was not observed, so actual RUL is unavailable.")

    controls_left, controls_right = st.columns(2)
    if mode == OOF_EVALUATION:
        show_actual = controls_left.checkbox("Show actual RUL", value=False, disabled=not rows["event_observed"].astype(bool).any())
    else:
        controls_left.checkbox("Show actual RUL", value=False, disabled=True, help="Actual-RUL comparison is only available for observed OOF rows.")
        show_actual = False
    q25_available = "warning_rul_q25" in rows.columns and rows["warning_rul_q25"].notna().any()
    show_q25 = controls_right.checkbox("Show conservative warning estimate", value=False, disabled=not q25_available)
    if not q25_available:
        controls_right.caption("No frozen q25 warning values are available in this artifact.")

    actual_rul, absolute_error = actual_comparison(row, mode)
    metrics = st.columns(5)
    _metric(metrics[0], "Primary expected RUL", f"{float(row['predicted_expected_rul']):.1f} cycles")
    _metric(metrics[1], "Predicted degradation-warning cycle", f"{predicted_event_cycle(row):.1f}")
    _metric(metrics[2], "Endpoint within 20 cycles", f"{float(row['event_probability_20']):.1%}")
    q25 = conservative_q25(row) if show_q25 else None
    _metric(metrics[3], "Conservative q25 warning RUL", f"{q25:.1f} cycles" if q25 is not None else "Not shown")
    _metric(metrics[4], "Actual RUL / absolute error", f"{actual_rul:.1f} / {absolute_error:.1f} cycles" if actual_rul is not None else "Unavailable")
    st.caption(
        f"Display-only warning level: **{warning_level(float(row['event_probability_20']))}**. "
        "Low, Elevated, and High use dashboard communication thresholds, not trained model outputs or validated operational safety thresholds."
    )

    st.plotly_chart(build_main_rul_figure(rows, mode, show_actual_rul=show_actual, show_conservative_warning=show_q25), width="stretch")
    st.subheader("Held-out fold survival curve" if mode == OOF_EVALUATION else "Five-fold ensemble diagnostic survival curve")
    if mode == OOF_EVALUATION:
        st.caption("This curve is reconstructed only from the selected battery’s declared held-out fold, which did not train on that battery.")
    else:
        st.caption("This five-fold average is diagnostic only; some component models may have trained on the historical battery, so it is not an accuracy view.")
    try:
        curve = _survival_curve_for_selection(battery_id, cycle, mode, row)
        st.plotly_chart(build_survival_curve_figure(curve, mode), width="stretch")
    except Exception as exc:
        st.error(f"Frozen survival curve unavailable: {exc}")
        return
    probabilities = horizon_probabilities(row)
    if probabilities:
        st.caption("Predicted endpoint probability by horizon: " + " · ".join(f"{horizon}: {value:.1%}" for horizon, value in probabilities.items()))
    st.caption(
        "The 200-cycle maximum is a model horizon, not proof that the battery will fail at cycle 200. "
        "Any ensemble spread is model disagreement, not a calibrated uncertainty or confidence interval."
    )
