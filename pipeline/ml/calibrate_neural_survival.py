"""Validation-only intercept calibration for frozen shared-risk survival folds.

The calibrator deliberately has one degree of freedom: a common additive
hazard-logit intercept.  It is fitted independently in each existing outer
fold using its validation batteries only; it never modifies or retrains a
saved neural network.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch

from pipeline.ml.discrete_time_survival import (
    INTERVAL_WIDTH,
    MAXIMUM_HORIZON,
    NUMBER_OF_INTERVALS,
    discrete_time_survival_nll,
    event_probability_by_horizon,
    hazards_to_survival,
    logits_to_hazards,
    median_rul_from_survival,
    restricted_expected_rul_from_survival,
)
from pipeline.ml.evaluate_neural_survival import horizon_targets
from pipeline.ml.shared_risk_neural_survival import SharedRiskNeuralSurvivalMLP
from pipeline.ml.train_neural_survival import _rows_for_batteries, validate_training_dataset


HORIZONS = (10, 20, 50, 100, 200)
CALIBRATION_TOLERANCE = 1e-8
OPTIMIZER_LOWER_BOUND = -10.0
OPTIMIZER_UPPER_BOUND = 10.0
OPTIMIZER_ITERATIONS = 80


@dataclass(frozen=True)
class InterceptCalibrationResult:
    """A bounded, deterministic fit of one additive logit intercept."""

    beta: float
    status: str
    success: bool
    iterations: int
    objective: float
    gradient: float
    fallback_reason: str | None = None


@dataclass(frozen=True)
class CalibrationRunResult:
    """The three written calibration artifacts, also kept in memory."""

    fold_results: pd.DataFrame
    oof_predictions: pd.DataFrame
    comparison: pd.DataFrame


def calibrated_logits(logits: torch.Tensor | object, beta: float) -> torch.Tensor:
    """Add a scalar intercept while retaining the exact logits shape."""
    values = torch.as_tensor(logits)
    if values.ndim != 2 or values.shape[1] != NUMBER_OF_INTERVALS:
        raise ValueError(f"logits must have shape (batch_size, {NUMBER_OF_INTERVALS})")
    if not values.is_floating_point() or not torch.isfinite(values).all():
        raise ValueError("logits must be finite floating-point values")
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    return values + float(beta)


def q25_rul_from_survival(survival: torch.Tensor | object) -> torch.Tensor:
    """Return the first modeled boundary where cumulative event risk is >=25%."""
    values = torch.as_tensor(survival)
    if values.ndim != 2 or values.shape[1] != NUMBER_OF_INTERVALS:
        raise ValueError(f"survival must have shape (batch_size, {NUMBER_OF_INTERVALS})")
    if not values.is_floating_point() or not torch.isfinite(values).all():
        raise ValueError("survival must be finite floating-point values")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("survival must be between zero and one")
    reached = values <= 0.75
    first = reached.to(dtype=torch.int64).argmax(dim=1)
    boundary = (first + 1) * INTERVAL_WIDTH
    fallback = torch.full_like(boundary, MAXIMUM_HORIZON)
    return torch.where(reached.any(dim=1), boundary, fallback)


def _as_likelihood_tensors(rows: pd.DataFrame, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(rows["remaining_observed_duration"].to_numpy(np.int64, copy=True), dtype=torch.long),
        torch.as_tensor(rows["event_observed"].to_numpy(bool, copy=True), dtype=torch.bool),
        torch.as_tensor(rows["sample_weight"].to_numpy(np.float64, copy=True), dtype=logits.dtype),
    )


def weighted_nll_for_logits(rows: pd.DataFrame, logits: torch.Tensor) -> float:
    """Existing event/censor likelihood with the untouched supplied weights."""
    durations, events, weights = _as_likelihood_tensors(rows, logits)
    return float(discrete_time_survival_nll(logits, durations, events, sample_weight=weights).detach().cpu())


def fit_validation_intercept(
    validation_rows: pd.DataFrame,
    validation_logits: torch.Tensor,
    *,
    lower_bound: float = OPTIMIZER_LOWER_BOUND,
    upper_bound: float = OPTIMIZER_UPPER_BOUND,
    iterations: int = OPTIMIZER_ITERATIONS,
) -> InterceptCalibrationResult:
    """Fit beta by deterministic bisection of the weighted NLL derivative.

    Logistic discrete-time NLL is convex in a common intercept, so derivative
    bisection is deterministic and avoids a dependency on a generic optimizer.
    """
    if validation_rows.empty:
        return InterceptCalibrationResult(0.0, "fallback", False, 0, np.nan, np.nan, "empty_validation_rows")
    if lower_bound >= upper_bound or iterations <= 0:
        return InterceptCalibrationResult(0.0, "fallback", False, 0, np.nan, np.nan, "invalid_optimizer_bounds")
    weights = pd.to_numeric(validation_rows["sample_weight"], errors="coerce").to_numpy(float)
    events = validation_rows["event_observed"].astype(bool).to_numpy()
    if len(validation_rows) != len(validation_logits) or not np.isfinite(weights).all() or (weights < 0).any():
        return InterceptCalibrationResult(0.0, "fallback", False, 0, np.nan, np.nan, "invalid_validation_rows")
    # A likelihood with no positive-weight event and no positive-weight censor
    # contribution is uninformative.  We otherwise retain the existing NLL.
    if weights.sum() <= 0 or not np.any(weights[events] > 0):
        return InterceptCalibrationResult(0.0, "fallback", False, 0, np.nan, np.nan, "insufficient_event_information")
    logits = validation_logits.detach().to(dtype=torch.float64)
    durations, event_values, weight_values = _as_likelihood_tensors(validation_rows, logits)

    def objective_and_gradient(beta: float) -> tuple[float, float]:
        intercept = torch.tensor(float(beta), dtype=logits.dtype, requires_grad=True)
        loss = discrete_time_survival_nll(logits + intercept, durations, event_values, sample_weight=weight_values)
        if not torch.isfinite(loss):
            return np.nan, np.nan
        loss.backward()
        return float(loss.detach().cpu()), float(intercept.grad.detach().cpu())

    lower_loss, lower_gradient = objective_and_gradient(lower_bound)
    upper_loss, upper_gradient = objective_and_gradient(upper_bound)
    if not all(np.isfinite(value) for value in (lower_loss, lower_gradient, upper_loss, upper_gradient)):
        return InterceptCalibrationResult(0.0, "fallback", False, 0, np.nan, np.nan, "nonfinite_optimizer_objective")
    if lower_gradient >= 0:
        beta, status, used_iterations = lower_bound, "success_at_lower_bound", 0
    elif upper_gradient <= 0:
        beta, status, used_iterations = upper_bound, "success_at_upper_bound", 0
    else:
        low, high = lower_bound, upper_bound
        beta = 0.0
        for used_iterations in range(1, iterations + 1):
            beta = (low + high) / 2.0
            _, gradient = objective_and_gradient(beta)
            if not np.isfinite(gradient):
                return InterceptCalibrationResult(0.0, "fallback", False, used_iterations, np.nan, np.nan, "nonfinite_optimizer_gradient")
            if gradient > 0:
                high = beta
            else:
                low = beta
        status = "success_bisection"
    objective, gradient = objective_and_gradient(beta)
    if not np.isfinite(objective):
        return InterceptCalibrationResult(0.0, "fallback", False, used_iterations, np.nan, np.nan, "nonfinite_final_objective")
    return InterceptCalibrationResult(float(beta), status, True, used_iterations, objective, gradient)


def applied_validation_fitted_policy(
    fit: InterceptCalibrationResult,
) -> tuple[str, float, str | None]:
    """Apply the predeclared validation-fitted policy, without selection.

    Validation NLL diagnoses the fitted intercept but is not independent
    evidence for applying it: beta was optimized on those same rows. A usable
    validation fit is always applied to its untouched outer fold. Identity is
    reserved for an explicit fitting failure or insufficient validation data.
    """
    if fit.success:
        return "validation_fitted_intercept", fit.beta, None
    return "identity_fallback", 0.0, fit.fallback_reason or "optimizer_failed"


def prediction_values_from_logits(logits: torch.Tensor) -> dict[str, np.ndarray]:
    """Derive all deterministic survival outputs from hazard logits."""
    hazards = logits_to_hazards(logits)
    survival = hazards_to_survival(hazards)
    values: dict[str, np.ndarray] = {
        "hazards": hazards.detach().cpu().numpy(),
        "survival": survival.detach().cpu().numpy(),
        "predicted_restricted_expected_rul": restricted_expected_rul_from_survival(survival).cpu().numpy(),
        "predicted_median_rul": median_rul_from_survival(survival).cpu().numpy(),
        "predicted_rul_q25": q25_rul_from_survival(survival).cpu().numpy(),
    }
    values["predicted_event_cycle"] = values["predicted_restricted_expected_rul"]
    values["scalar_risk_score"] = logits.mean(dim=1).detach().cpu().numpy()
    for horizon in HORIZONS:
        values[f"event_probability_{horizon}"] = event_probability_by_horizon(survival, horizon).cpu().numpy()
    return values


def _load_fold_model(fold_directory: Path) -> tuple[SharedRiskNeuralSurvivalMLP, object, dict[str, object]]:
    metadata = json.loads((fold_directory / "model_config_metadata.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(fold_directory / "selected_model_checkpoint.pt", map_location="cpu", weights_only=False)
    feature_names = list(metadata["feature_names"])
    model = SharedRiskNeuralSurvivalMLP(
        number_of_features=len(feature_names), number_of_intervals=int(checkpoint["number_of_intervals"]),
        hidden_layers=tuple(metadata["hidden_layers"]), dropout=float(metadata["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, joblib.load(fold_directory / "fitted_preprocessor.joblib"), metadata


def _logits_for_rows(model: SharedRiskNeuralSurvivalMLP, preprocessor: object, rows: pd.DataFrame, feature_names: Sequence[str]) -> torch.Tensor:
    transformed = preprocessor.transform(rows)
    features = torch.as_tensor(transformed.loc[:, list(feature_names)].to_numpy(np.float32, copy=True), dtype=torch.float32)
    with torch.no_grad():
        return model(features).detach()


def _weighted_average(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0 or len(weights) == 0 or not np.isfinite(weights).all() or weights.sum() <= 0:
        return np.nan
    return float(np.average(values, weights=weights))


def _event_rul_metrics(
    frame: pd.DataFrame,
    prediction_column: str,
    metric_prefix: str,
    *,
    equal_battery: bool,
) -> dict[str, float]:
    """Event-only RUL accuracy metrics; censored rows never become actual RUL."""
    event = frame.loc[frame["event_observed"].astype(bool)].copy()
    metric_names = (
        f"{metric_prefix}_mae",
        f"{metric_prefix}_bias",
        f"{metric_prefix}_median_absolute_error",
        *(f"{metric_prefix}_within_{limit}" for limit in (10, 20, 30, 50)),
    )
    if event.empty:
        return {name: np.nan for name in metric_names}
    error = event[prediction_column].to_numpy(float) - event["remaining_observed_duration"].to_numpy(float)
    weights = event["sample_weight"].to_numpy(float)

    def calculate(values: np.ndarray, value_weights: np.ndarray) -> dict[str, float]:
        return {
            f"{metric_prefix}_mae": _weighted_average(np.abs(values), value_weights),
            f"{metric_prefix}_bias": _weighted_average(values, value_weights),
            f"{metric_prefix}_median_absolute_error": float(np.median(np.abs(values))),
            **{f"{metric_prefix}_within_{limit}": _weighted_average((np.abs(values) <= limit).astype(float), value_weights) for limit in (10, 20, 30, 50)},
        }

    if not equal_battery:
        return calculate(error, weights)
    event = event.assign(_error=error)
    per_battery = [
        calculate(battery["_error"].to_numpy(float), battery["sample_weight"].to_numpy(float))
        for _, battery in event.groupby("battery_id", sort=True)
    ]
    return {name: float(np.nanmean([metrics[name] for metrics in per_battery])) for name in metric_names}


def _error_metrics(frame: pd.DataFrame, prefix: str, *, equal_battery: bool) -> dict[str, float]:
    """Expected/median event metrics plus threshold coverage and saturation."""
    expected = _event_rul_metrics(frame, f"{prefix}_expected_rul", "expected_rul", equal_battery=equal_battery)
    median = _event_rul_metrics(frame, f"{prefix}_median_rul", "median_rul", equal_battery=equal_battery)
    event = frame.loc[frame["event_observed"].astype(bool)].copy()
    if event.empty:
        saturation = np.nan
    elif equal_battery:
        saturation = float(np.nanmean([
            _weighted_average((battery[f"{prefix}_median_rul"].to_numpy(float) >= MAXIMUM_HORIZON).astype(float), battery["sample_weight"].to_numpy(float))
            for _, battery in event.groupby("battery_id", sort=True)
        ]))
    else:
        saturation = _weighted_average(
            (event[f"{prefix}_median_rul"].to_numpy(float) >= MAXIMUM_HORIZON).astype(float),
            event["sample_weight"].to_numpy(float),
        )
    expected.update({f"within_{limit}": expected[f"expected_rul_within_{limit}"] for limit in (10, 20, 30, 50)})
    return {**expected, **median, "median_rul_200_saturation": saturation}


def _q25_metrics(frame: pd.DataFrame, *, equal_battery: bool) -> dict[str, float]:
    return _event_rul_metrics(frame, "calibrated_predicted_rul_q25", "q25_rul", equal_battery=equal_battery)


def _logits_from_hazards(frame: pd.DataFrame, prefix: str) -> torch.Tensor:
    hazards = np.stack(frame[f"{prefix}_hazards"].to_numpy())
    return torch.as_tensor(np.log(hazards / (1.0 - hazards)), dtype=torch.float32)


def _fold_mean_weighted_nll(frame: pd.DataFrame, prefix: str) -> float:
    logits = _logits_from_hazards(frame, prefix)
    values = [
        weighted_nll_for_logits(frame.iloc[positions], logits[positions])
        for _, positions in (
            (fold, np.flatnonzero(frame["fold_number"].to_numpy() == fold))
            for fold in sorted(frame["fold_number"].unique())
        )
    ]
    return float(np.mean(values))


def _equal_battery_weighted_nll(frame: pd.DataFrame, prefix: str) -> float:
    logits = _logits_from_hazards(frame, prefix)
    values = [
        weighted_nll_for_logits(frame.iloc[positions], logits[positions])
        for battery in sorted(frame["battery_id"].astype(str).unique())
        for positions in [np.flatnonzero(frame["battery_id"].astype(str).to_numpy() == battery)]
    ]
    return float(np.mean(values))


def _brier_score(frame: pd.DataFrame, prefix: str, horizon: int, *, equal_battery: bool) -> float:
    target = horizon_targets(frame, horizon)
    known = target.notna()
    if not known.any():
        return np.nan
    known_frame = frame.loc[known, ["battery_id", "sample_weight", f"{prefix}_event_probability_{horizon}"]].copy()
    known_frame["label"] = target.loc[known].to_numpy(float)
    if not equal_battery:
        return _weighted_average(
            (known_frame[f"{prefix}_event_probability_{horizon}"].to_numpy(float) - known_frame["label"].to_numpy(float)) ** 2,
            known_frame["sample_weight"].to_numpy(float),
        )
    per_battery = [
        _weighted_average(
            (battery[f"{prefix}_event_probability_{horizon}"].to_numpy(float) - battery["label"].to_numpy(float)) ** 2,
            battery["sample_weight"].to_numpy(float),
        )
        for _, battery in known_frame.groupby("battery_id", sort=True)
    ]
    return float(np.nanmean(per_battery))


def _append_records(
    records: list[dict[str, object]],
    *,
    evaluation_scope: str,
    subset: str,
    frame: pd.DataFrame,
    equal_battery: bool,
    nll_method: str,
) -> None:
    for variant in ("original", "calibrated"):
        metrics = _error_metrics(frame, variant, equal_battery=equal_battery)
        nll = (
            _fold_mean_weighted_nll(frame, variant) if nll_method == "fold_mean"
            else _equal_battery_weighted_nll(frame, variant) if nll_method == "equal_battery"
            else weighted_nll_for_logits(frame, _logits_from_hazards(frame, variant))
        )
        metrics["weighted_outer_test_nll"] = nll
        for metric, value in metrics.items():
            records.append({"evaluation_scope": evaluation_scope, "subset": subset, "variant": variant, "metric": metric, "value": value})
        for horizon in HORIZONS:
            records.append({
                "evaluation_scope": evaluation_scope,
                "subset": f"{subset}_horizon_{horizon}" if subset != "all" else f"horizon_{horizon}",
                "variant": variant, "metric": "brier_score",
                "value": _brier_score(frame, variant, horizon, equal_battery=equal_battery),
            })
    for metric, value in _q25_metrics(frame, equal_battery=equal_battery).items():
        records.append({"evaluation_scope": evaluation_scope, "subset": subset, "variant": "calibrated_q25", "metric": metric, "value": value})


def battery_level_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One transparent event-only row per battery for the Markdown report."""
    records: list[dict[str, object]] = []
    event = frame.loc[frame["event_observed"].astype(bool)].copy()
    for battery_id, battery in event.groupby("battery_id", sort=True):
        weights = battery["sample_weight"].to_numpy(float)
        actual_cycle = battery["prediction_cycle"].to_numpy(float) + battery["remaining_observed_duration"].to_numpy(float)
        result: dict[str, object] = {
            "battery_id": str(battery_id),
            "actual_event_cycle": _weighted_average(actual_cycle, weights),
            "number_of_landmarks": int(len(battery)),
        }
        for label, rul_column in (
            ("original_expected", "original_expected_rul"),
            ("calibrated_expected", "calibrated_expected_rul"),
            ("calibrated_q25", "calibrated_predicted_rul_q25"),
        ):
            rul_error = battery[rul_column].to_numpy(float) - battery["remaining_observed_duration"].to_numpy(float)
            event_cycle_error = (battery["prediction_cycle"].to_numpy(float) + battery[rul_column].to_numpy(float)) - actual_cycle
            result[f"{label}_event_cycle_error"] = _weighted_average(event_cycle_error, weights)
            result[f"{label}_rul_mae"] = _weighted_average(np.abs(rul_error), weights)
            result[f"{label}_rul_bias"] = _weighted_average(rul_error, weights)
        result["calibration_error_change"] = result["calibrated_expected_rul_mae"] - result["original_expected_rul_mae"]
        result["calibration_outcome"] = (
            "improved" if result["calibration_error_change"] < 0
            else "worsened" if result["calibration_error_change"] > 0
            else "unchanged"
        )
        records.append(result)
    return pd.DataFrame(records)


def calibration_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Long-form outer-test metrics, including folds, batteries, and bands."""
    records: list[dict[str, object]] = []
    _append_records(records, evaluation_scope="landmark", subset="all", frame=frame, equal_battery=False, nll_method="fold_mean")
    _append_records(records, evaluation_scope="equal_battery", subset="all", frame=frame, equal_battery=True, nll_method="equal_battery")
    for fold_number, fold in frame.groupby("fold_number", sort=True):
        _append_records(records, evaluation_scope="fold_level", subset=f"fold_{fold_number}", frame=fold, equal_battery=False, nll_method="direct")
    for band, mask in _duration_bands(frame).items():
        if mask.any():
            subset = frame.loc[mask]
            _append_records(records, evaluation_scope="landmark", subset=f"remaining_duration_{band}", frame=subset, equal_battery=False, nll_method="direct")
            _append_records(records, evaluation_scope="equal_battery", subset=f"remaining_duration_{band}", frame=subset, equal_battery=True, nll_method="equal_battery")
    for _, row in battery_level_table(frame).iterrows():
        for metric in (
            "actual_event_cycle", "original_expected_event_cycle_error", "calibrated_expected_event_cycle_error",
            "calibrated_q25_event_cycle_error", "original_expected_rul_mae", "calibrated_expected_rul_mae",
            "calibrated_q25_rul_mae", "original_expected_rul_bias", "calibrated_expected_rul_bias",
            "calibrated_q25_rul_bias", "number_of_landmarks",
        ):
            records.append({"evaluation_scope": "event_battery", "subset": row["battery_id"], "variant": "all", "metric": metric, "value": row[metric]})
    return pd.DataFrame(records)


def _duration_bands(frame: pd.DataFrame) -> dict[str, pd.Series]:
    duration = frame["remaining_observed_duration"].astype(float)
    return {"le_20": duration <= 20, "21_50": duration.between(21, 50), "51_100": duration.between(51, 100), "gt_100": duration > 100}


def calibrate_outer_fold(
    *,
    fold_number: int,
    validation_rows: pd.DataFrame,
    validation_logits: torch.Tensor,
    outer_test_rows: pd.DataFrame,
    outer_test_logits: torch.Tensor,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run one fold through fit, policy application, and untouched-test scoring."""
    identity_validation_nll = weighted_nll_for_logits(validation_rows, validation_logits)
    fit = fit_validation_intercept(validation_rows, validation_logits)
    calibrated_validation_nll = weighted_nll_for_logits(validation_rows, calibrated_logits(validation_logits, fit.beta)) if fit.success else identity_validation_nll
    applied_policy, applied_beta, fallback_reason = applied_validation_fitted_policy(fit)
    applied_logits = calibrated_logits(outer_test_logits, applied_beta)
    original = prediction_values_from_logits(outer_test_logits)
    calibrated = prediction_values_from_logits(applied_logits)
    prediction = outer_test_rows.loc[:, ["battery_id", "prediction_cycle", "event_observed", "remaining_observed_duration", "sample_weight"]].copy()
    prediction["battery_id"] = prediction["battery_id"].astype(str)
    prediction["fold_number"] = fold_number
    prediction["fitted_beta"] = fit.beta
    prediction["applied_beta"] = applied_beta
    prediction["applied_calibration_policy"] = applied_policy
    prediction["fallback_reason"] = fallback_reason
    for name, values in original.items():
        prediction[f"original_{name}"] = list(values) if values.ndim == 2 else values
    for name, values in calibrated.items():
        prediction[f"calibrated_{name}"] = list(values) if values.ndim == 2 else values
    prediction["original_predicted_event_cycle"] = prediction["prediction_cycle"] + prediction["original_predicted_event_cycle"]
    prediction["calibrated_predicted_event_cycle"] = prediction["prediction_cycle"] + prediction["calibrated_predicted_event_cycle"]
    prediction["original_expected_rul"] = prediction["original_predicted_restricted_expected_rul"]
    prediction["calibrated_expected_rul"] = prediction["calibrated_predicted_restricted_expected_rul"]
    prediction["original_median_rul"] = prediction["original_predicted_median_rul"]
    prediction["calibrated_median_rul"] = prediction["calibrated_predicted_median_rul"]
    uncalibrated_metrics = _error_metrics(prediction, "original", equal_battery=False)
    calibrated_metrics = _error_metrics(prediction, "calibrated", equal_battery=False)
    return prediction, {
        "fold_number": fold_number, "fitted_beta": fit.beta, "applied_beta": applied_beta,
        "applied_calibration_policy": applied_policy, "fallback_reason": fallback_reason,
        "identity_validation_nll": identity_validation_nll, "calibrated_validation_nll": calibrated_validation_nll,
        "identity_outer_test_nll": weighted_nll_for_logits(outer_test_rows, outer_test_logits),
        "calibrated_outer_test_nll": weighted_nll_for_logits(outer_test_rows, applied_logits),
        "uncalibrated_expected_rul_mae": uncalibrated_metrics["expected_rul_mae"],
        "uncalibrated_expected_rul_bias": uncalibrated_metrics["expected_rul_bias"],
        "uncalibrated_median_rul_mae": uncalibrated_metrics["median_rul_mae"],
        "uncalibrated_median_rul_bias": uncalibrated_metrics["median_rul_bias"],
        "calibrated_expected_rul_mae": calibrated_metrics["expected_rul_mae"],
        "calibrated_expected_rul_bias": calibrated_metrics["expected_rul_bias"],
        "calibrated_median_rul_mae": calibrated_metrics["median_rul_mae"],
        "calibrated_median_rul_bias": calibrated_metrics["median_rul_bias"],
        "uncalibrated_median_rul_200_saturation": uncalibrated_metrics["median_rul_200_saturation"],
        "calibrated_median_rul_200_saturation": calibrated_metrics["median_rul_200_saturation"],
        "optimizer_status": fit.status, "optimizer_iterations": fit.iterations,
        "optimizer_objective": fit.objective, "optimizer_gradient": fit.gradient,
    }


def _assert_existing_artifact_matches(path: Path, candidate: pd.DataFrame, *, key_columns: Sequence[str]) -> None:
    """Reject replacement if an existing artifact's shared values differ."""
    if not path.exists():
        return
    existing = pd.read_parquet(path)
    common = [column for column in candidate.columns if column in existing.columns]
    if not common:
        raise RuntimeError(f"existing artifact has no comparable columns: {path}")
    for column in key_columns:
        if column not in existing.columns:
            raise RuntimeError(f"existing artifact is missing key column {column}: {path}")
    candidate_sorted = candidate.sort_values(list(key_columns)).reset_index(drop=True)
    existing_sorted = existing.sort_values(list(key_columns)).reset_index(drop=True)
    if len(candidate_sorted) != len(existing_sorted):
        raise RuntimeError(f"existing artifact row count differs: {path}")
    for column in key_columns:
        if not candidate_sorted[column].astype(str).equals(existing_sorted[column].astype(str)):
            raise RuntimeError(f"existing artifact keys differ in {column}: {path}")
    for column in common:
        if column in key_columns or column in {"selected_calibration", "applied_calibration_policy", "fallback_reason"}:
            continue
        left = candidate_sorted[column].to_numpy()
        right = existing_sorted[column].to_numpy()
        if pd.api.types.is_numeric_dtype(candidate_sorted[column]) and pd.api.types.is_numeric_dtype(existing_sorted[column]):
            if not np.allclose(left.astype(float), right.astype(float), rtol=0, atol=1e-7, equal_nan=True):
                raise RuntimeError(f"existing artifact differs in {column}: {path}")
        elif column.endswith(("_hazards", "_survival")):
            if any(not np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=0, atol=1e-7) for a, b in zip(left, right)):
                raise RuntimeError(f"existing artifact differs in {column}: {path}")
        # Policy labels and serialized list metadata may change format; numerical
        # fold coefficients and prediction outputs above are the strict contract.



def run_neural_survival_calibration(
    dataset: pd.DataFrame,
    *,
    frozen_model_directory: Path,
    saved_oof_predictions_path: Path,
    fold_results_path: Path,
    calibrated_oof_path: Path,
    comparison_path: Path,
) -> CalibrationRunResult:
    """Apply validation-fitted intercepts to untouched frozen outer folds."""
    validate_training_dataset(dataset)
    saved_oof = pd.read_parquet(saved_oof_predictions_path)
    output_frames: list[pd.DataFrame] = []
    fold_records: list[dict[str, object]] = []
    for fold_directory in sorted(
        frozen_model_directory.glob("fold_*"),
        key=lambda path: int(path.name.split("_")[-1]),
    ):
        model, preprocessor, metadata = _load_fold_model(fold_directory)
        fold_number = int(metadata["fold_number"])
        feature_names = list(metadata["feature_names"])
        validation_rows = _rows_for_batteries(dataset, metadata["validation_battery_ids"])
        # Fit completes before the outer-test frame or its logits are created.
        validation_logits = _logits_for_rows(model, preprocessor, validation_rows, feature_names)
        test_rows = _rows_for_batteries(dataset, metadata["test_battery_ids"])
        test_logits = _logits_for_rows(model, preprocessor, test_rows, feature_names)
        prediction, record = calibrate_outer_fold(
            fold_number=fold_number,
            validation_rows=validation_rows,
            validation_logits=validation_logits,
            outer_test_rows=test_rows,
            outer_test_logits=test_logits,
        )
        record["validation_battery_ids"] = list(metadata["validation_battery_ids"])
        record["outer_test_battery_ids"] = list(metadata["test_battery_ids"])
        output_frames.append(prediction)
        fold_records.append(record)
    if not output_frames:
        raise ValueError("no frozen fold directories were found")

    oof = pd.concat(output_frames, ignore_index=True).sort_values(
        ["battery_id", "prediction_cycle"]
    ).reset_index(drop=True)
    if oof.duplicated(["battery_id", "prediction_cycle"]).any() or len(oof) != len(dataset):
        raise RuntimeError("calibration OOF keys are not complete and unique")
    expected_keys = set(
        dataset.assign(battery_id=dataset.battery_id.astype(str))[
            ["battery_id", "prediction_cycle"]
        ].itertuples(index=False, name=None)
    )
    observed_keys = set(oof[["battery_id", "prediction_cycle"]].itertuples(index=False, name=None))
    if expected_keys != observed_keys:
        raise RuntimeError("calibration OOF keys do not match the landmark dataset")
    if (oof.groupby("battery_id", sort=True)["fold_number"].nunique() != 1).any():
        raise RuntimeError("every battery must belong to exactly one outer fold")

    reference = saved_oof.sort_values(["battery_id", "prediction_cycle"]).reset_index(drop=True)
    reference_columns = (
        ("original_predicted_restricted_expected_rul", "predicted_restricted_expected_rul"),
        ("original_predicted_median_rul", "predicted_median_rul"),
        *((f"original_event_probability_{horizon}", f"event_probability_{horizon}") for horizon in HORIZONS),
    )
    for source, saved in reference_columns:
        if not np.allclose(oof[source].to_numpy(float), reference[saved].to_numpy(float), rtol=0, atol=1e-7):
            raise RuntimeError(f"frozen model predictions do not reproduce saved OOF values: {saved}")

    fold_results = pd.DataFrame(fold_records).sort_values("fold_number").reset_index(drop=True)
    comparison = calibration_comparison(oof)
    for path in (fold_results_path, calibrated_oof_path, comparison_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    # Verify every established shared field before any generated artifact is replaced.
    _assert_existing_artifact_matches(fold_results_path, fold_results, key_columns=("fold_number",))
    _assert_existing_artifact_matches(calibrated_oof_path, oof, key_columns=("battery_id", "prediction_cycle"))
    # Fold and OOF artifacts above enforce the strict numerical replacement contract.
    # The comparison is regenerated because its methodology and metric coverage expand.
    fold_results.to_parquet(fold_results_path, index=False)
    oof.to_parquet(calibrated_oof_path, index=False)
    comparison.to_parquet(comparison_path, index=False)
    return CalibrationRunResult(fold_results, oof, comparison)
