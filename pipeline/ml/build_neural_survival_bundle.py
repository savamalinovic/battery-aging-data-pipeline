"""Build the deterministic runtime bundle for frozen shared-risk models.

This module copies already-trained artifacts only.  It contains no model
selection, calibration fitting, or training code.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd


BUNDLE_FORMAT_VERSION = "1.0.0"
MODEL_FAMILY = "shared_risk_discrete_time_neural_survival"
ENDPOINT_DEFINITION = "relative_capacity_le_80pct_early_baseline"
VALIDATION_RULE = "rule_two_of_next_three"
INTERVAL_WIDTH = 10
NUMBER_OF_INTERVALS = 20
MAXIMUM_HORIZON = 200
PRIMARY_INFERENCE_POLICY = "uncalibrated_survival_ensemble"
WARNING_POLICY = "validation_fitted_intercept_q25"
FOLD_FILE_NAMES = (
    "selected_model_checkpoint.pt",
    "fitted_preprocessor.joblib",
    "model_config_metadata.json",
    "preprocessing_metadata.json",
)


def sha256_file(path: Path) -> str:
    """Return the byte-level SHA-256 digest for *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _required_metadata(metadata: dict[str, Any], fold_number: int) -> None:
    required = {
        "architecture",
        "feature_names",
        "hidden_layers",
        "dropout",
        "fold_number",
        "random_seed",
        "training_config",
    }
    missing = sorted(required.difference(metadata))
    if missing:
        raise ValueError(f"fold {fold_number} model metadata is missing: {', '.join(missing)}")
    if int(metadata["fold_number"]) != fold_number:
        raise ValueError(f"fold metadata number does not match fold_{fold_number}")
    if not isinstance(metadata["feature_names"], list) or not metadata["feature_names"]:
        raise ValueError(f"fold {fold_number} must declare nonempty feature_names")
    training = metadata["training_config"]
    for key, expected in (
        ("interval_width", INTERVAL_WIDTH),
        ("number_of_intervals", NUMBER_OF_INTERVALS),
        ("maximum_horizon", MAXIMUM_HORIZON),
    ):
        if int(training.get(key, -1)) != expected:
            raise ValueError(f"fold {fold_number} metadata has unexpected {key}")


def _calibration_betas(path: Path, fold_numbers: list[int]) -> dict[int, float]:
    values = pd.read_parquet(path)
    required = {"fold_number", "applied_beta", "applied_calibration_policy"}
    missing = sorted(required.difference(values.columns))
    if missing:
        raise ValueError("calibration results are missing: " + ", ".join(missing))
    if values["fold_number"].duplicated().any():
        raise ValueError("calibration results contain duplicate fold_number values")
    by_fold = values.set_index("fold_number")
    if set(by_fold.index.astype(int)) != set(fold_numbers):
        raise ValueError("calibration results do not exactly cover the frozen folds")
    betas = {int(fold): float(by_fold.loc[fold, "applied_beta"]) for fold in fold_numbers}
    if not all(pd.notna(beta) and float("-inf") < beta < float("inf") for beta in betas.values()):
        raise ValueError("calibration results contain a non-finite applied_beta")
    return betas


def _fold_manifest(source_fold: Path, destination_fold: Path, beta: float) -> dict[str, object]:
    model_metadata_path = source_fold / "model_config_metadata.json"
    preprocessing_path = source_fold / "preprocessing_metadata.json"
    metadata = json.loads(model_metadata_path.read_text(encoding="utf-8"))
    fold_number = int(metadata["fold_number"])
    _required_metadata(metadata, fold_number)
    preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    if list(metadata["feature_names"]) != list(preprocessing.get("transformed_feature_order", [])):
        raise ValueError(f"fold {fold_number} feature metadata is inconsistent")
    destination_fold.mkdir(parents=True, exist_ok=False)
    for filename in FOLD_FILE_NAMES:
        source = source_fold / filename
        if not source.is_file():
            raise FileNotFoundError(f"missing frozen fold artifact: {source}")
        shutil.copyfile(source, destination_fold / filename)
    copied_hashes = {filename: sha256_file(destination_fold / filename) for filename in FOLD_FILE_NAMES}
    source_hashes = {filename: sha256_file(source_fold / filename) for filename in FOLD_FILE_NAMES}
    if copied_hashes != source_hashes:
        raise RuntimeError(f"copied bytes do not match source fold {fold_number}")
    return {
        "fold_number": fold_number,
        "architecture": {
            "name": metadata["architecture"],
            "hidden_layers": list(metadata["hidden_layers"]),
            "dropout": float(metadata["dropout"]),
            "risk_head_has_bias": bool(metadata.get("risk_head_has_bias", False)),
            "trainable_parameter_count": int(metadata.get("trainable_parameter_count", 0)),
        },
        "feature_policy": {
            "feature_set": metadata.get("feature_set"),
            "feature_names": list(metadata["feature_names"]),
            "input_feature_order": list(preprocessing.get("input_feature_order", [])),
            "transformed_feature_order": list(preprocessing.get("transformed_feature_order", [])),
            "battery_id_is_neural_feature": False,
        },
        "checkpoint_filename": "selected_model_checkpoint.pt",
        "preprocessor_filename": "fitted_preprocessor.joblib",
        "model_metadata_filename": "model_config_metadata.json",
        "preprocessing_metadata_filename": "preprocessing_metadata.json",
        "checkpoint_sha256": copied_hashes["selected_model_checkpoint.pt"],
        "preprocessor_sha256": copied_hashes["fitted_preprocessor.joblib"],
        "source_metadata_sha256": {
            "model_config_metadata.json": copied_hashes["model_config_metadata.json"],
            "preprocessing_metadata.json": copied_hashes["preprocessing_metadata.json"],
        },
        "calibration_beta": beta,
        "random_seed": metadata["random_seed"],
    }


def _validate_built_bundle(bundle_directory: Path) -> None:
    """Validate hashes and required invariants without loading model objects."""
    manifest_path = bundle_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("bundle_format_version") != BUNDLE_FORMAT_VERSION:
        raise ValueError("built bundle has an unexpected format version")
    folds = manifest.get("folds")
    if not isinstance(folds, list) or len(folds) != manifest.get("fold_model_count"):
        raise ValueError("built bundle has invalid fold declarations")
    for fold in folds:
        fold_directory = bundle_directory / f"fold_{int(fold['fold_number'])}"
        pairs = (
            (fold["checkpoint_filename"], fold["checkpoint_sha256"]),
            (fold["preprocessor_filename"], fold["preprocessor_sha256"]),
            (fold["model_metadata_filename"], fold["source_metadata_sha256"]["model_config_metadata.json"]),
            (fold["preprocessing_metadata_filename"], fold["source_metadata_sha256"]["preprocessing_metadata.json"]),
        )
        for filename, expected_hash in pairs:
            artifact = fold_directory / filename
            if not artifact.is_file() or sha256_file(artifact) != expected_hash:
                raise ValueError(f"built bundle hash validation failed for {artifact}")


def build_neural_survival_bundle(
    source_model_directory: Path,
    calibration_results_path: Path,
    destination_directory: Path,
) -> Path:
    """Copy frozen folds into an atomically replaced, deterministic bundle."""
    source_model_directory = Path(source_model_directory)
    calibration_results_path = Path(calibration_results_path)
    destination_directory = Path(destination_directory)
    fold_paths = sorted(
        (path for path in source_model_directory.glob("fold_*") if path.is_dir()),
        key=lambda path: int(path.name.removeprefix("fold_")),
    )
    fold_numbers = [int(path.name.removeprefix("fold_")) for path in fold_paths]
    if fold_numbers != [1, 2, 3, 4, 5]:
        raise ValueError("frozen source must contain exactly fold_1 through fold_5")
    betas = _calibration_betas(calibration_results_path, fold_numbers)
    destination_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary_directory = Path(tempfile.mkdtemp(prefix=f".{destination_directory.name}.tmp-", dir=destination_directory.parent))
    try:
        fold_entries = [_fold_manifest(source, temporary_directory / source.name, betas[int(source.name.removeprefix("fold_"))]) for source in fold_paths]
        manifest = {
            "bundle_format_version": BUNDLE_FORMAT_VERSION,
            "model_family": MODEL_FAMILY,
            "endpoint_definition": ENDPOINT_DEFINITION,
            "validation_rule": VALIDATION_RULE,
            "interval_width": INTERVAL_WIDTH,
            "number_of_intervals": NUMBER_OF_INTERVALS,
            "maximum_horizon": MAXIMUM_HORIZON,
            "primary_inference_policy": PRIMARY_INFERENCE_POLICY,
            "optional_warning_policy": WARNING_POLICY,
            "fold_model_count": len(fold_entries),
            "folds": fold_entries,
            "ensemble_spread_statement": "Model-disagreement diagnostics are not confidence intervals or calibrated uncertainty.",
            "deterministic_content": True,
            "creation_timestamp": None,
        }
        (temporary_directory / "manifest.json").write_text(_canonical_json(manifest), encoding="utf-8")
        _validate_built_bundle(temporary_directory)
        backup_directory: Path | None = None
        if destination_directory.exists():
            backup_directory = destination_directory.parent / f".{destination_directory.name}.previous-{os.getpid()}"
            if backup_directory.exists():
                shutil.rmtree(backup_directory)
            os.replace(destination_directory, backup_directory)
        try:
            os.replace(temporary_directory, destination_directory)
        except Exception:
            if backup_directory is not None and backup_directory.exists():
                os.replace(backup_directory, destination_directory)
            raise
        if backup_directory is not None and backup_directory.exists():
            shutil.rmtree(backup_directory)
        return destination_directory
    except Exception:
        if temporary_directory.exists():
            shutil.rmtree(temporary_directory)
        raise
