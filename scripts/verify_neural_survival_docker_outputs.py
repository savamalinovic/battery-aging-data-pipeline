#!/usr/bin/env python3
"""Compare local and container neural-survival batch outputs semantically.

Parquet bytes are intentionally not compared: writer metadata can differ
between environments even when the inference values are the same.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


KEY_COLUMNS = ("battery_id", "prediction_cycle")
HORIZONS = (10, 20, 50, 100, 200)
PREDICTION_REQUIRED_COLUMNS = {
    "battery_id", "prediction_cycle", "prediction_source", "evaluation_notice",
    "primary_policy", "predicted_expected_rul", "predicted_median_rul",
    "predicted_rul_q25", "predicted_event_cycle", "expected_rul_model_mean",
    "expected_rul_model_std", "expected_rul_model_min", "expected_rul_model_max",
    "model_spread_label", *(f"predicted_event_probability_{horizon}" for horizon in HORIZONS),
}
ELIGIBILITY_REQUIRED_COLUMNS = {
    "battery_id", "status", "reason", "usable_cycle_count",
    "observed_degradation_warning_cycle",
}
ELIGIBILITY_STATUSES = {
    "eligible", "endpoint_already_observed", "missing_metadata",
    "metadata_without_health_rows", "health_rows_present_but_all_excluded",
    "insufficient_usable_cycles",
}
PREDICTION_FORBIDDEN_COLUMNS = {
    "actual_rul", "prediction_error", "fold_number", "event_observed",
    "event_cycle", "censor_cycle", "remaining_observed_duration",
}


class VerificationError(ValueError):
    """Raised when outputs do not satisfy the batch inference contract."""


@dataclass(frozen=True)
class VerificationSummary:
    prediction_row_count: int
    eligibility_row_count: int
    keys_and_categorical_values_exact: bool
    maximum_absolute_numeric_difference: float
    maximum_difference_column: str | None
    every_numeric_value_exact: bool
    manifest_sha256: str | None


@dataclass(frozen=True)
class _NumericComparison:
    maximum_absolute_difference: float
    exact: bool


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise VerificationError(f"{label} is missing required columns: {', '.join(missing)}")


def _require_unique_keys(frame: pd.DataFrame, keys: tuple[str, ...], label: str) -> None:
    _require_columns(frame, set(keys), label)
    if frame.duplicated(list(keys)).any():
        raise VerificationError(f"{label} contains duplicate {'/'.join(keys)} keys")


def _check_prediction_contract(frame: pd.DataFrame, label: str) -> None:
    _require_columns(frame, PREDICTION_REQUIRED_COLUMNS, label)
    _require_unique_keys(frame, KEY_COLUMNS, label)
    forbidden = set(PREDICTION_FORBIDDEN_COLUMNS.intersection(frame.columns))
    forbidden.update(column for column in frame.columns if column.startswith("actual_") or column.endswith("_error"))
    if forbidden:
        raise VerificationError(f"{label} contains forbidden target, OOF, actual-RUL, or error columns: {', '.join(sorted(forbidden))}")
    for column, expected in (
        ("prediction_source", "five_fold_ensemble_batch_inference"),
        ("evaluation_notice", "production_inference_not_oof_accuracy"),
        ("model_spread_label", "model_disagreement_not_confidence_interval"),
    ):
        if not frame[column].eq(expected).all():
            raise VerificationError(f"{label} has an invalid {column}")


def _check_eligibility_contract(frame: pd.DataFrame, label: str) -> None:
    _require_columns(frame, ELIGIBILITY_REQUIRED_COLUMNS, label)
    _require_unique_keys(frame, ("battery_id",), label)
    statuses = set(frame["status"].dropna().astype(str))
    unknown = sorted(statuses.difference(ELIGIBILITY_STATUSES))
    if unknown:
        raise VerificationError(f"{label} has unsupported eligibility statuses: {', '.join(unknown)}")
    observed = frame["status"].eq("endpoint_already_observed")
    if frame.loc[observed, "observed_degradation_warning_cycle"].isna().any():
        raise VerificationError(f"{label} observed endpoints are missing endpoint cycles")
    if frame.loc[~observed, "observed_degradation_warning_cycle"].notna().any():
        raise VerificationError(f"{label} non-observed endpoints contain endpoint cycles")


def _compare_column(reference: pd.Series, actual: pd.Series, name: str, rtol: float, atol: float) -> _NumericComparison | None:
    if not reference.isna().equals(actual.isna()):
        raise VerificationError(f"column {name} has different null positions")
    numeric = pd.api.types.is_numeric_dtype(reference) and pd.api.types.is_numeric_dtype(actual)
    if not numeric:
        mask = ~reference.isna()
        if not reference.loc[mask].astype(str).equals(actual.loc[mask].astype(str)):
            raise VerificationError(f"categorical/string column {name} differs")
        return None
    mask = ~reference.isna()
    left = reference.loc[mask].to_numpy(dtype=float)
    right = actual.loc[mask].to_numpy(dtype=float)
    differences = np.abs(left - right)
    maximum = float(differences.max()) if len(differences) else 0.0
    if not np.allclose(left, right, rtol=rtol, atol=atol, equal_nan=False):
        raise VerificationError(f"numeric column {name} exceeds rtol={rtol:g}, atol={atol:g}; max_abs_diff={maximum:.12g}")
    return _NumericComparison(maximum, bool(np.array_equal(left, right)))


def _compare_frames(reference: pd.DataFrame, actual: pd.DataFrame, label: str, *, keys: tuple[str, ...], rtol: float, atol: float) -> list[tuple[str, _NumericComparison]]:
    _require_unique_keys(reference, keys, f"reference {label}")
    _require_unique_keys(actual, keys, f"container {label}")
    if len(reference) != len(actual):
        raise VerificationError(f"{label} row counts differ: reference={len(reference)}, container={len(actual)}")
    if set(reference.columns) != set(actual.columns):
        raise VerificationError(f"{label} column sets differ")
    reference_sorted = reference.sort_values(list(keys), kind="mergesort").reset_index(drop=True)
    actual_sorted = actual.sort_values(list(keys), kind="mergesort").reset_index(drop=True)
    if not reference_sorted.loc[:, list(keys)].astype(str).equals(actual_sorted.loc[:, list(keys)].astype(str)):
        raise VerificationError(f"{label} key sets differ")
    results: list[tuple[str, _NumericComparison]] = []
    for column in reference.columns:
        comparison = _compare_column(reference_sorted[column], actual_sorted[column], column, rtol, atol)
        if comparison is not None:
            results.append((column, comparison))
    return results


def verify_outputs(
    reference_predictions: Path,
    reference_eligibility: Path,
    container_predictions: Path,
    container_eligibility: Path,
    *,
    rtol: float = 1e-7,
    atol: float = 1e-8,
    reference_bundle_manifest: Path | None = None,
    container_bundle_manifest: Path | None = None,
) -> VerificationSummary:
    reference_predictions_frame = pd.read_parquet(reference_predictions)
    container_predictions_frame = pd.read_parquet(container_predictions)
    _check_prediction_contract(reference_predictions_frame, "reference predictions")
    _check_prediction_contract(container_predictions_frame, "container predictions")
    comparisons = _compare_frames(reference_predictions_frame, container_predictions_frame, "predictions", keys=KEY_COLUMNS, rtol=rtol, atol=atol)
    reference_eligibility_frame = pd.read_parquet(reference_eligibility)
    container_eligibility_frame = pd.read_parquet(container_eligibility)
    _check_eligibility_contract(reference_eligibility_frame, "reference eligibility")
    _check_eligibility_contract(container_eligibility_frame, "container eligibility")
    comparisons.extend(_compare_frames(reference_eligibility_frame, container_eligibility_frame, "eligibility", keys=("battery_id",), rtol=rtol, atol=atol))
    if (reference_bundle_manifest is None) != (container_bundle_manifest is None):
        raise VerificationError("supply both bundle manifests or neither")
    manifest_sha256: str | None = None
    if reference_bundle_manifest is not None:
        manifest_sha256 = _sha256(reference_bundle_manifest)
        if manifest_sha256 != _sha256(container_bundle_manifest):
            raise VerificationError("bundle manifest SHA-256 differs")
    maximum_column, maximum_comparison = max(comparisons, key=lambda item: item[1].maximum_absolute_difference, default=(None, _NumericComparison(0.0, True)))
    return VerificationSummary(
        prediction_row_count=len(reference_predictions_frame),
        eligibility_row_count=len(reference_eligibility_frame),
        keys_and_categorical_values_exact=True,
        maximum_absolute_numeric_difference=maximum_comparison.maximum_absolute_difference,
        maximum_difference_column=maximum_column,
        every_numeric_value_exact=all(comparison.exact for _, comparison in comparisons),
        manifest_sha256=manifest_sha256,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-predictions", type=Path, required=True)
    parser.add_argument("--reference-eligibility", type=Path, required=True)
    parser.add_argument("--container-predictions", type=Path, required=True)
    parser.add_argument("--container-eligibility", type=Path, required=True)
    parser.add_argument("--reference-bundle-manifest", type=Path)
    parser.add_argument("--container-bundle-manifest", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-7)
    parser.add_argument("--atol", type=float, default=1e-8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = verify_outputs(
            args.reference_predictions, args.reference_eligibility,
            args.container_predictions, args.container_eligibility,
            rtol=args.rtol, atol=args.atol,
            reference_bundle_manifest=args.reference_bundle_manifest,
            container_bundle_manifest=args.container_bundle_manifest,
        )
    except (OSError, VerificationError, ValueError) as exc:
        print(f"output verification failed: {exc}", file=sys.stderr)
        return 2
    print(
        "output verification passed: "
        f"prediction_rows={summary.prediction_row_count} "
        f"eligibility_rows={summary.eligibility_row_count} "
        f"keys_and_categories_exact={summary.keys_and_categorical_values_exact} "
        f"max_abs_numeric_diff={summary.maximum_absolute_numeric_difference:.12g} "
        f"max_diff_column={summary.maximum_difference_column} "
        f"numeric_values_exact={summary.every_numeric_value_exact} "
        f"manifest_sha256={summary.manifest_sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
