"""Safe local publication of frozen five-fold neural-survival predictions."""

from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.ml.build_neural_survival_bundle import sha256_file
from pipeline.ml.build_survival_inference_features import (
    ELIGIBILITY_COLUMNS,
    SUPPORTED_ELIGIBILITY_STATUSES,
    build_survival_inference_features,
)
from pipeline.ml.neural_survival_inference import (
    load_neural_survival_bundle,
    required_inference_features,
    run_neural_survival_inference,
)


PREDICTION_SOURCE = "five_fold_ensemble_batch_inference"
EVALUATION_NOTICE = "production_inference_not_oof_accuracy"
MODEL_SPREAD_LABEL = "model_disagreement_not_confidence_interval"
HORIZONS = (10, 20, 50, 100, 200)
PREDICTION_REQUIRED_COLUMNS = (
    "battery_id", "prediction_cycle", "prediction_source", "evaluation_notice",
    "primary_policy", "predicted_expected_rul", "predicted_median_rul",
    "predicted_rul_q25", "predicted_event_cycle",
    *(f"predicted_event_probability_{horizon}" for horizon in HORIZONS),
    "expected_rul_model_mean", "expected_rul_model_std", "expected_rul_model_min",
    "expected_rul_model_max", "model_spread_label",
)
FORBIDDEN_BATCH_OUTPUT_COLUMNS = {
    "actual_rul", "prediction_error", "fold_number", "event_observed",
    "event_cycle", "censor_cycle", "remaining_observed_duration",
}


@dataclass(frozen=True)
class BatchInferenceSummary:
    input_battery_count: int
    eligible_battery_count: int
    excluded_battery_count: int
    prediction_row_count: int
    prediction_mode: str
    include_calibrated_warning: bool
    output_path: Path
    eligibility_output_path: Path
    bundle_manifest_sha256: str


def _require_input_file(path: Path, label: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing or not a file: {path}")
    return path


def _validate_destinations(output_path: Path, eligibility_path: Path, overwrite: bool) -> None:
    if output_path == eligibility_path:
        raise ValueError("prediction and eligibility output paths must differ")
    for path in (output_path, eligibility_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite existing output without overwrite=True: {path}")
        if path.exists() and path.is_dir():
            raise IsADirectoryError(f"output path is a directory: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)


def _finite_nonnegative(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"batch prediction output has nonfinite or negative {column}")


def _validate_prediction_output(predictions: pd.DataFrame, *, require_nonempty: bool) -> None:
    missing = sorted(set(PREDICTION_REQUIRED_COLUMNS).difference(predictions.columns))
    if missing:
        raise ValueError("batch prediction output is missing columns: " + ", ".join(missing))
    if require_nonempty and predictions.empty:
        raise ValueError("batch prediction output is empty despite eligible batteries")
    forbidden = sorted(FORBIDDEN_BATCH_OUTPUT_COLUMNS.intersection(predictions.columns))
    if forbidden:
        raise ValueError("batch prediction output contains forbidden columns: " + ", ".join(forbidden))
    if predictions.duplicated(["battery_id", "prediction_cycle"]).any():
        raise ValueError("batch prediction output contains duplicate battery/cycle keys")
    if not predictions["prediction_source"].eq(PREDICTION_SOURCE).all():
        raise ValueError("batch prediction output has an invalid prediction source")
    if not predictions["evaluation_notice"].eq(EVALUATION_NOTICE).all():
        raise ValueError("batch prediction output has an invalid evaluation notice")
    if not predictions["model_spread_label"].eq(MODEL_SPREAD_LABEL).all():
        raise ValueError("batch prediction output has an invalid model spread label")
    _finite_nonnegative(predictions, ("predicted_expected_rul", "predicted_median_rul", "predicted_rul_q25"))
    expected_event = pd.to_numeric(predictions["prediction_cycle"], errors="coerce") + pd.to_numeric(predictions["predicted_expected_rul"], errors="coerce")
    actual_event = pd.to_numeric(predictions["predicted_event_cycle"], errors="coerce")
    if not np.isfinite(actual_event).all() or not np.allclose(actual_event, expected_event, rtol=1e-10, atol=1e-12):
        raise ValueError("predicted_event_cycle must equal prediction_cycle plus expected RUL")
    probabilities = predictions.loc[:, [f"predicted_event_probability_{horizon}" for horizon in HORIZONS]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("event probabilities must be finite and within [0, 1]")
    if (np.diff(probabilities, axis=1) < -1e-12).any():
        raise ValueError("event probabilities must be nondecreasing by horizon")
    warning_columns = tuple(column for column in predictions.columns if column.startswith("warning_") and column != "warning_policy")
    if warning_columns:
        _finite_nonnegative(predictions, warning_columns)
        warning_probabilities = tuple(column for column in warning_columns if column.startswith("warning_event_probability_"))
        if warning_probabilities:
            warning_values = predictions.loc[:, list(warning_probabilities)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(warning_values).all() or (warning_values < 0).any() or (warning_values > 1).any():
                raise ValueError("warning event probabilities must be finite and within [0, 1]")


def _validate_eligibility_output(eligibility: pd.DataFrame, predictions: pd.DataFrame, mode: str) -> None:
    missing = sorted(set(ELIGIBILITY_COLUMNS).difference(eligibility.columns))
    if missing:
        raise ValueError("eligibility output is missing columns: " + ", ".join(missing))
    if eligibility["battery_id"].duplicated().any():
        raise ValueError("eligibility output contains duplicate battery IDs")
    unknown = sorted(set(eligibility["status"].dropna()) - set(SUPPORTED_ELIGIBILITY_STATUSES))
    if unknown:
        raise ValueError("eligibility output contains unsupported statuses: " + ", ".join(unknown))
    observed = eligibility["status"].eq("endpoint_already_observed")
    if eligibility.loc[observed, "observed_degradation_warning_cycle"].isna().any():
        raise ValueError("observed endpoints must record observed_degradation_warning_cycle")
    if eligibility.loc[~observed, "observed_degradation_warning_cycle"].notna().any():
        raise ValueError("only observed endpoints may have observed_degradation_warning_cycle")
    prediction_batteries = set(predictions["battery_id"].astype(str))
    endpoint_batteries = set(eligibility.loc[observed, "battery_id"].astype(str))
    if mode == "latest":
        eligible_batteries = set(eligibility.loc[eligibility["status"].eq("eligible"), "battery_id"].astype(str))
        if prediction_batteries != eligible_batteries or len(predictions) != len(eligible_batteries):
            raise ValueError("latest prediction batteries do not reconcile with eligible batteries")
        if prediction_batteries.intersection(endpoint_batteries):
            raise ValueError("endpoint_already_observed batteries must have no latest prediction")
    elif not prediction_batteries.issubset(set(eligibility["battery_id"].astype(str))):
        raise ValueError("prediction batteries are absent from eligibility output")


def _temp_path(final_path: Path, label: str) -> Path:
    return final_path.parent / f".{final_path.name}.{label}-{uuid.uuid4().hex}.parquet"


def _cleanup(paths: list[Path]) -> None:
    for path in paths:
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def _write_and_validate_temp(frame: pd.DataFrame, path: Path, validator) -> None:
    frame.to_parquet(path, index=False)
    validator(pd.read_parquet(path))


def _publish_pair(predictions: pd.DataFrame, eligibility: pd.DataFrame, output_path: Path, eligibility_path: Path, mode: str) -> None:
    prediction_tmp = _temp_path(output_path, "tmp")
    eligibility_tmp = _temp_path(eligibility_path, "tmp")
    prediction_backup = _temp_path(output_path, "previous")
    eligibility_backup = _temp_path(eligibility_path, "previous")
    paths = [prediction_tmp, eligibility_tmp, prediction_backup, eligibility_backup]
    originals = ((output_path, prediction_backup), (eligibility_path, eligibility_backup))
    moved: list[tuple[Path, Path]] = []
    promoted: list[Path] = []
    require_nonempty = bool(eligibility["status"].eq("eligible").any())
    try:
        _write_and_validate_temp(predictions, prediction_tmp, lambda frame: _validate_prediction_output(frame, require_nonempty=require_nonempty))
        _write_and_validate_temp(eligibility, eligibility_tmp, lambda frame: _validate_eligibility_output(frame, predictions, mode))
        for final, backup in originals:
            if final.exists():
                os.replace(final, backup)
                moved.append((final, backup))
        os.replace(prediction_tmp, output_path)
        promoted.append(output_path)
        os.replace(eligibility_tmp, eligibility_path)
        promoted.append(eligibility_path)
    except Exception:
        for final in promoted:
            if final.exists():
                final.unlink()
        for final, backup in reversed(moved):
            if backup.exists():
                os.replace(backup, final)
        raise
    finally:
        _cleanup(paths)


def run_batch_neural_survival_inference(*, health_path: Path, metadata_path: Path, bundle_directory: Path, output_path: Path, eligibility_output_path: Path, mode: str = "latest", landmark_stride: int = 5, include_calibrated_warning: bool = False, overwrite: bool = False) -> BatchInferenceSummary:
    health_path = _require_input_file(health_path, "health input")
    metadata_path = _require_input_file(metadata_path, "metadata input")
    output_path, eligibility_output_path = Path(output_path), Path(eligibility_output_path)
    _validate_destinations(output_path, eligibility_output_path, overwrite)
    health, metadata = pd.read_parquet(health_path), pd.read_csv(metadata_path)
    bundle = load_neural_survival_bundle(Path(bundle_directory))
    features = build_survival_inference_features(health, metadata, mode=mode, landmark_stride=landmark_stride)
    eligibility = features.attrs["eligibility_summary"].copy()
    required = required_inference_features(bundle)
    selected = features.loc[:, ["battery_id", "prediction_cycle", *required]].copy()
    if selected.empty:
        predictions = pd.DataFrame(columns=PREDICTION_REQUIRED_COLUMNS)
    else:
        predictions = run_neural_survival_inference(bundle, selected, include_calibrated_warning=include_calibrated_warning).predictions.copy()
        predictions.insert(2, "prediction_source", PREDICTION_SOURCE)
        predictions.insert(3, "evaluation_notice", EVALUATION_NOTICE)
        predictions = predictions.sort_values(["battery_id", "prediction_cycle"], kind="mergesort").reset_index(drop=True)
    _validate_prediction_output(predictions, require_nonempty=bool(eligibility["status"].eq("eligible").any()))
    _validate_eligibility_output(eligibility, predictions, mode)
    _publish_pair(predictions, eligibility, output_path, eligibility_output_path, mode)
    eligible = int(eligibility["status"].eq("eligible").sum())
    return BatchInferenceSummary(len(eligibility), eligible, len(eligibility) - eligible, len(predictions), mode, include_calibrated_warning, output_path, eligibility_output_path, sha256_file(Path(bundle_directory) / "manifest.json"))
