"""OOF held-out-fold selection and strict dashboard artifact-contract tests."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from dashboard.neural_survival import (
    ENSEMBLE_DIAGNOSTIC,
    OOF_EVALUATION,
    NeuralSurvivalArtifactError,
    build_survival_curve_figure,
    fold_survival_for_number,
    survival_curve_for_mode,
    validate_prediction_artifact,
)


@dataclass
class Fold:
    fold_number: int


@dataclass
class Bundle:
    folds: tuple[Fold, ...]


@dataclass
class Result:
    fold_survival: np.ndarray
    ensemble_survival: np.ndarray


def curve(start: float) -> np.ndarray:
    return np.linspace(start, start - 0.19, 20)


def result_and_bundle() -> tuple[Result, Bundle]:
    # Intentionally non-numeric order demonstrates that lookup uses fold numbers.
    bundle = Bundle((Fold(2), Fold(4), Fold(1)))
    folds = np.asarray([[curve(0.90), curve(0.80), curve(0.70)]])
    ensemble = folds.mean(axis=1)
    return Result(folds, ensemble), bundle


def valid_oof() -> pd.DataFrame:
    return pd.DataFrame({
        "battery_id": ["B1", "B1"], "prediction_cycle": [10, 20],
        "fold_number": [4, 4], "event_observed": [True, True],
        "actual_event_cycle": [50, 50], "actual_rul": [40.0, 30.0],
        "absolute_expected_rul_error": [1.0, 1.0],
        "predicted_expected_rul": [39.0, 29.0],
        "predicted_event_cycle_expected": [49.0, 49.0],
        "prediction_source": ["outer_fold_oof", "outer_fold_oof"],
        "event_probability_10": [0.1, 0.2], "event_probability_20": [0.2, 0.3],
        "event_probability_50": [0.4, 0.5], "event_probability_100": [0.6, 0.7],
        "event_probability_200": [0.8, 0.9],
    })


def test_oof_curve_selects_declared_held_out_fold_not_ensemble() -> None:
    result, bundle = result_and_bundle()
    row = valid_oof().iloc[0]
    selected = survival_curve_for_mode(result, bundle, OOF_EVALUATION, row)
    assert np.array_equal(selected, result.fold_survival[0, 1])  # declared fold 4
    assert not np.array_equal(selected, result.ensemble_survival[0])


def test_fold_lookup_uses_bundle_fold_numbers_and_requires_one_match() -> None:
    result, bundle = result_and_bundle()
    assert np.array_equal(fold_survival_for_number(result, bundle, 1), result.fold_survival[0, 2])
    duplicate = Bundle((Fold(4), Fold(4), Fold(1)))
    with pytest.raises(NeuralSurvivalArtifactError, match="exactly once"):
        fold_survival_for_number(result, duplicate, 4)


def test_diagnostic_mode_keeps_the_ensemble_curve() -> None:
    result, bundle = result_and_bundle()
    selected = survival_curve_for_mode(result, bundle, ENSEMBLE_DIAGNOSTIC, valid_oof().iloc[0])
    assert np.array_equal(selected, result.ensemble_survival[0])


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("fold_number", np.nan, "missing required columns|invalid fold_number"),
        ("fold_number", 1.5, "invalid fold_number"),
        ("fold_number", 6, "unsupported fold_number"),
        ("event_observed", "False", "boolean values"),
        ("predicted_expected_rul", -1.0, "nonnegative"),
    ],
)
def test_oof_contract_rejects_invalid_fold_events_and_rul(column: str, value: object, match: str) -> None:
    artifact = valid_oof()
    artifact[column] = artifact[column].astype(object)
    artifact.loc[0, column] = value
    with pytest.raises(NeuralSurvivalArtifactError, match=match):
        validate_prediction_artifact(artifact, OOF_EVALUATION)


def test_missing_fold_and_inconsistent_battery_fold_are_rejected() -> None:
    with pytest.raises(NeuralSurvivalArtifactError, match="fold_number"):
        validate_prediction_artifact(valid_oof().drop(columns="fold_number"), OOF_EVALUATION)
    inconsistent = valid_oof(); inconsistent.loc[1, "fold_number"] = 3
    with pytest.raises(NeuralSurvivalArtifactError, match="multiple folds"):
        validate_prediction_artifact(inconsistent, OOF_EVALUATION)


def test_mode_specific_chart_titles_are_unambiguous() -> None:
    values = curve(0.9)
    assert "Held-out fold survival curve" in build_survival_curve_figure(values, OOF_EVALUATION).layout.title.text
    assert "Five-fold ensemble diagnostic survival curve" in build_survival_curve_figure(values, ENSEMBLE_DIAGNOSTIC).layout.title.text
