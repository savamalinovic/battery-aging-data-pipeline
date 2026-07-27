"""Validation and Plotly helpers for the frozen neural-survival dashboard.

This module has no Streamlit imports or module-level artifact loads.  Importing
it cannot start training, calibration, or dashboard rendering.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go

OOF_EVALUATION = "OOF evaluation"
ENSEMBLE_DIAGNOSTIC = "Ensemble diagnostic"
OOF_SOURCE = "outer_fold_oof"
ENSEMBLE_SOURCE = "five_fold_ensemble_diagnostic"
PREDICTION_MODES = (OOF_EVALUATION, ENSEMBLE_DIAGNOSTIC)
PREDICTION_KEYS = ("battery_id", "prediction_cycle")
MODEL_HORIZON_CYCLES = 200
INTERVAL_WIDTH_CYCLES = 10
# Display-only communication bands, not trained outputs or safety thresholds.
DISPLAY_WARNING_LOW_MAX = 0.10
DISPLAY_WARNING_ELEVATED_MAX = 0.25
SUPPORTED_FOLD_NUMBERS = (1, 2, 3, 4, 5)


class NeuralSurvivalArtifactError(ValueError):
    """The dashboard cannot safely use a prediction artifact."""


COMMON_REQUIRED_COLUMNS = {
    "battery_id", "prediction_cycle", "predicted_expected_rul",
    "prediction_source",
}
OOF_REQUIRED_COLUMNS = COMMON_REQUIRED_COLUMNS | {
    "event_observed", "actual_event_cycle", "actual_rul",
    "absolute_expected_rul_error", "predicted_event_cycle_expected", "fold_number",
    "event_probability_10", "event_probability_20", "event_probability_50",
    "event_probability_100", "event_probability_200",
}
ENSEMBLE_REQUIRED_COLUMNS = COMMON_REQUIRED_COLUMNS | {"predicted_event_cycle"}


def mode_source(mode: str) -> str:
    if mode == OOF_EVALUATION:
        return OOF_SOURCE
    if mode == ENSEMBLE_DIAGNOSTIC:
        return ENSEMBLE_SOURCE
    raise NeuralSurvivalArtifactError(f"unknown neural-survival mode: {mode}")


def load_prediction_artifact(path: Path, mode: str) -> pd.DataFrame:
    """Read and fully validate one immutable dashboard prediction artifact."""
    path = Path(path)
    if not path.is_file():
        raise NeuralSurvivalArtifactError(
            f"required {mode.lower()} prediction artifact is missing: {path}"
        )
    try:
        artifact = pd.read_parquet(path)
    except Exception as exc:
        raise NeuralSurvivalArtifactError(
            f"could not read {mode.lower()} prediction artifact: {path}"
        ) from exc
    return validate_prediction_artifact(artifact, mode)


def _validate_oof_fold_and_events(result: pd.DataFrame) -> pd.Series:
    fold_values = pd.to_numeric(result["fold_number"], errors="coerce")
    if fold_values.isna().any() or not np.isfinite(fold_values).all() or not np.equal(fold_values, np.floor(fold_values)).all():
        raise NeuralSurvivalArtifactError("OOF prediction artifact has invalid fold_number values")
    folds = fold_values.astype("int64")
    if not folds.isin(SUPPORTED_FOLD_NUMBERS).all():
        raise NeuralSurvivalArtifactError("OOF prediction artifact has unsupported fold_number values")
    if (result.assign(_fold_number=folds).groupby("battery_id")["_fold_number"].nunique() != 1).any():
        raise NeuralSurvivalArtifactError("OOF prediction artifact assigns a battery to multiple folds")
    raw_observed = result["event_observed"]
    if raw_observed.isna().any() or not raw_observed.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise NeuralSurvivalArtifactError("OOF event_observed must contain boolean values")
    result["fold_number"] = folds
    result["event_observed"] = raw_observed.astype(bool)
    return result["event_observed"]

def validate_prediction_artifact(artifact: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Reject mixed sources, malformed keys, and fabricated censored outcomes."""
    if not isinstance(artifact, pd.DataFrame) or artifact.empty:
        raise NeuralSurvivalArtifactError(f"{mode} prediction artifact is empty")
    expected_source = mode_source(mode)
    required = OOF_REQUIRED_COLUMNS if mode == OOF_EVALUATION else ENSEMBLE_REQUIRED_COLUMNS
    missing = sorted(required.difference(artifact.columns))
    if missing:
        raise NeuralSurvivalArtifactError(
            f"{mode} prediction artifact is missing required columns: {', '.join(missing)}"
        )
    if artifact.loc[:, list(PREDICTION_KEYS)].isna().any().any():
        raise NeuralSurvivalArtifactError(f"{mode} prediction artifact has null battery/cycle keys")
    if artifact.duplicated(list(PREDICTION_KEYS)).any():
        raise NeuralSurvivalArtifactError(
            f"{mode} prediction artifact contains duplicate battery_id/prediction_cycle keys"
        )
    sources = set(artifact["prediction_source"].dropna().astype(str))
    if sources != {expected_source}:
        labels = ", ".join(sorted(sources)) or "<missing>"
        raise NeuralSurvivalArtifactError(
            f"{mode} prediction artifact has invalid inference source labels: {labels}"
        )
    result = artifact.copy()
    cycles = pd.to_numeric(result["prediction_cycle"], errors="coerce")
    if cycles.isna().any() or not np.isfinite(cycles).all() or not np.equal(cycles, np.floor(cycles)).all():
        raise NeuralSurvivalArtifactError(f"{mode} prediction artifact has invalid prediction cycles")
    result["battery_id"] = result["battery_id"].astype(str)
    result["prediction_cycle"] = cycles.astype("int64")
    if mode == OOF_EVALUATION:
        _validate_oof_fold_and_events(result)
    for horizon in (10, 20, 50, 100, 200):
        standard_name = f"event_probability_{horizon}"
        generated_name = f"predicted_event_probability_{horizon}"
        if standard_name not in result and generated_name in result:
            result[standard_name] = result[generated_name]
    if "event_probability_20" not in result:
        raise NeuralSurvivalArtifactError(f"{mode} prediction artifact is missing required event_probability_20 values")
    for column in ("predicted_expected_rul", "event_probability_20"):
        values = pd.to_numeric(result[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise NeuralSurvivalArtifactError(f"{mode} prediction artifact has invalid {column}")
        result[column] = values.astype(float)
    if (result["predicted_expected_rul"] < 0).any():
        raise NeuralSurvivalArtifactError(f"{mode} predicted expected RUL must be nonnegative")
    for probability_column in [column for column in result.columns if column.startswith("event_probability_")]:
        probabilities = pd.to_numeric(result[probability_column], errors="coerce")
        if probabilities.isna().any() or not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise NeuralSurvivalArtifactError(f"{mode} event probabilities must be finite and between zero and one")
        result[probability_column] = probabilities.astype(float)
    if ((result["event_probability_20"] < 0) | (result["event_probability_20"] > 1)).any():
        raise NeuralSurvivalArtifactError(f"{mode} event probabilities must be between zero and one")
    if mode == OOF_EVALUATION:
        observed = result["event_observed"]
        protected = ["actual_event_cycle", "actual_rul", "absolute_expected_rul_error"]
        if result.loc[~observed, protected].notna().any().any():
            raise NeuralSurvivalArtifactError("censored OOF rows must retain null actual RUL and prediction errors")
        if result.loc[observed, protected].isna().any().any():
            raise NeuralSurvivalArtifactError("observed OOF rows must include actual RUL and prediction error")
    return result


def battery_rows(artifact: pd.DataFrame, battery_id: str) -> pd.DataFrame:
    """Return a selected battery trajectory in stable original-cycle order."""
    selected = artifact.loc[artifact["battery_id"].astype(str) == str(battery_id)].copy()
    return selected.sort_values("prediction_cycle", kind="mergesort").reset_index(drop=True)


def selected_cycle_row(rows: pd.DataFrame, prediction_cycle: int) -> pd.Series:
    selected = rows.loc[rows["prediction_cycle"] == int(prediction_cycle)]
    if len(selected) != 1:
        raise NeuralSurvivalArtifactError("selected battery/cycle prediction is unavailable")
    return selected.iloc[0]


def predicted_event_cycle(row: pd.Series) -> float:
    return float(row["prediction_cycle"]) + float(row["predicted_expected_rul"])


def actual_comparison(row: pd.Series, mode: str) -> tuple[float | None, float | None]:
    """Never expose an actual comparison outside observed OOF data."""
    if mode != OOF_EVALUATION or not bool(row.get("event_observed", False)):
        return None, None
    actual = row.get("actual_rul")
    error = row.get("absolute_expected_rul_error")
    if pd.isna(actual) or pd.isna(error):
        return None, None
    return float(actual), float(error)


def conservative_q25(row: pd.Series) -> float | None:
    value = row.get("warning_rul_q25")
    return None if value is None or pd.isna(value) else float(value)


def warning_level(event_probability_20: float) -> str:
    """Communication-only warning rule; not a trained safety threshold."""
    probability = float(event_probability_20)
    if not 0 <= probability <= 1:
        raise ValueError("20-cycle event probability must be between zero and one")
    if probability < DISPLAY_WARNING_LOW_MAX:
        return "Low"
    if probability < DISPLAY_WARNING_ELEVATED_MAX:
        return "Elevated"
    return "High"


def build_main_rul_figure(rows: pd.DataFrame, mode: str, *, show_actual_rul: bool = False, show_conservative_warning: bool = False) -> go.Figure:
    """Make one RUL chart and only add optional lines to that same figure."""
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=rows["prediction_cycle"], y=rows["predicted_expected_rul"], mode="lines+markers",
        name="Primary expected RUL", line={"color": "#1f77b4", "width": 3},
        customdata=np.column_stack((rows["event_probability_20"],)),
        hovertemplate="Prediction cycle %{x}<br>Expected RUL %{y:.1f} cycles<br>Endpoint probability within 20 cycles %{customdata[0]:.1%}<extra></extra>",
    ))
    if show_actual_rul and mode == OOF_EVALUATION:
        actual = rows.loc[rows["event_observed"].astype(bool), ["prediction_cycle", "actual_rul"]].dropna()
        if not actual.empty:
            figure.add_trace(go.Scatter(
                x=actual["prediction_cycle"], y=actual["actual_rul"], mode="lines+markers",
                name="Actual RUL (observed endpoint)", line={"color": "#2ca02c", "width": 2},
                hovertemplate="Prediction cycle %{x}<br>Actual RUL %{y:.1f} cycles<extra></extra>",
            ))
    if show_conservative_warning and "warning_rul_q25" in rows:
        q25 = pd.to_numeric(rows["warning_rul_q25"], errors="coerce")
        if q25.notna().any():
            figure.add_trace(go.Scatter(
                x=rows["prediction_cycle"], y=q25, mode="lines", name="Conservative q25 warning RUL",
                line={"color": "#d62728", "width": 2, "dash": "dash"},
                hovertemplate="Prediction cycle %{x}<br>q25 warning RUL %{y:.1f} cycles<extra></extra>",
            ))
    figure.update_layout(
        title="Remaining cycles to the 80%-of-early-baseline degradation warning",
        xaxis_title="Original discharge / prediction cycle", yaxis_title="Remaining cycles until degradation warning",
        hovermode="x unified", height=460, margin={"l": 20, "r": 20, "t": 60, "b": 50},
        legend={"orientation": "h", "y": -0.22},
    )
    return figure


def validate_survival_curve(values: Iterable[float]) -> np.ndarray:
    curve = np.asarray(list(values), dtype=float)
    if curve.ndim != 1 or len(curve) != MODEL_HORIZON_CYCLES // INTERVAL_WIDTH_CYCLES:
        raise NeuralSurvivalArtifactError("survival curve must contain 20 ten-cycle probabilities")
    if not np.isfinite(curve).all() or ((curve < 0) | (curve > 1)).any():
        raise NeuralSurvivalArtifactError("survival curve probabilities must be finite and between zero and one")
    if np.any(np.diff(curve) > 1e-7):
        raise NeuralSurvivalArtifactError("survival curve must be monotonic non-increasing")
    return curve


def fold_survival_for_number(inference_result: Any, bundle: Any, fold_number: int, row_index: int = 0) -> np.ndarray:
    """Return one fold curve by its declared bundle fold number, never an implicit offset."""
    if isinstance(fold_number, bool) or not isinstance(fold_number, (int, np.integer)):
        raise NeuralSurvivalArtifactError("requested held-out fold number must be an integer")
    matches = [(index, fold) for index, fold in enumerate(bundle.folds) if int(fold.fold_number) == int(fold_number)]
    if len(matches) != 1:
        raise NeuralSurvivalArtifactError(f"requested held-out fold {fold_number} does not exist exactly once in the bundle")
    curves = np.asarray(inference_result.fold_survival, dtype=float)
    if curves.ndim != 3 or curves.shape[1] != len(bundle.folds) or not 0 <= row_index < curves.shape[0]:
        raise NeuralSurvivalArtifactError("frozen inference result has an invalid fold-survival shape")
    return validate_survival_curve(curves[row_index, matches[0][0]])

def survival_curve_for_mode(inference_result: Any, bundle: Any, mode: str, selected_row: pd.Series) -> np.ndarray:
    if mode == OOF_EVALUATION:
        if "fold_number" not in selected_row or pd.isna(selected_row["fold_number"]):
            raise NeuralSurvivalArtifactError("selected OOF row has no held-out fold number")
        fold_number = selected_row["fold_number"]
        if isinstance(fold_number, bool) or not isinstance(fold_number, (int, np.integer)):
            raise NeuralSurvivalArtifactError("selected OOF row has an invalid held-out fold number")
        return fold_survival_for_number(inference_result, bundle, int(fold_number))
    if mode == ENSEMBLE_DIAGNOSTIC:
        curves = np.asarray(inference_result.ensemble_survival, dtype=float)
        if curves.ndim != 2 or curves.shape[0] != 1:
            raise NeuralSurvivalArtifactError("frozen inference result has an invalid ensemble-survival shape")
        return validate_survival_curve(curves[0])
    raise NeuralSurvivalArtifactError(f"unknown neural-survival mode: {mode}")

def survival_curve_title(mode: str) -> str:
    if mode == OOF_EVALUATION:
        return "Held-out fold survival curve (maximum 200-cycle horizon)"
    if mode == ENSEMBLE_DIAGNOSTIC:
        return "Five-fold ensemble diagnostic survival curve (maximum 200-cycle horizon)"
    raise NeuralSurvivalArtifactError(f"unknown neural-survival mode: {mode}")

def build_survival_curve_figure(values: Iterable[float], mode: str = OOF_EVALUATION) -> go.Figure:
    curve = validate_survival_curve(values)
    future_cycles = np.arange(0, MODEL_HORIZON_CYCLES + INTERVAL_WIDTH_CYCLES, INTERVAL_WIDTH_CYCLES)
    figure = go.Figure(go.Scatter(
        x=future_cycles, y=np.concatenate(([1.0], curve)), mode="lines+markers",
        name="Probability remaining above threshold", line={"color": "#9467bd", "width": 3},
        hovertemplate="Future cycles %{x}<br>Probability %{y:.1%}<extra></extra>",
    ))
    figure.update_layout(
        title=survival_curve_title(mode),
        xaxis_title="Future cycles from prediction point (model horizon: 200 cycles)",
        yaxis_title="Probability of remaining above the degradation threshold",
        yaxis={"range": [0, 1.03], "tickformat": ".0%"}, height=420,
        margin={"l": 20, "r": 20, "t": 60, "b": 50},
    )
    return figure


def horizon_probabilities(row: pd.Series) -> dict[int, float]:
    return {
        horizon: float(row[f"event_probability_{horizon}"])
        for horizon in (10, 20, 50, 100, 200)
        if f"event_probability_{horizon}" in row and pd.notna(row[f"event_probability_{horizon}"])
    }
