from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS
from pipeline.ml import search_neural_survival_architectures as search_module
from pipeline.ml.search_neural_survival_architectures import (
    ArchitectureCandidate,
    candidate_parameter_count,
    run_architecture_search,
    select_candidate_id,
    validate_selected_oof_predictions,
)
from pipeline.ml.train_neural_survival import TrainingConfig


TEST_CANDIDATES = (
    ArchitectureCandidate("linear", (), 0.0, 0.001),
    ArchitectureCandidate("hidden8", (8,), 0.0, 0.001),
)


def _synthetic_dataset() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for battery_number in range(10):
        battery_id = f"A{battery_number:02d}"
        event_observed = battery_number < 4
        for landmark_number in range(2):
            row: dict[str, object] = {
                "battery_id": battery_id,
                "prediction_cycle": 5 * (landmark_number + 1),
                "event_observed": event_observed,
                "remaining_observed_duration": (
                    30 + battery_number + landmark_number
                ),
                "sample_weight": 0.5,
            }
            for feature_number, feature_name in enumerate(FEATURE_COLUMNS):
                row[feature_name] = (
                    battery_number
                    + landmark_number / 10
                    + feature_number / 100
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _run_small_search(
    dataset: pd.DataFrame,
    output: Path,
):
    return run_architecture_search(
        dataset,
        model_directory=output / "models",
        architecture_search_path=output / "search.parquet",
        fold_metrics_path=output / "metrics.parquet",
        oof_predictions_path=output / "oof.parquet",
        config=TrainingConfig(
            number_of_folds=2,
            validation_fraction=0.4,
            maximum_epochs=2,
            early_stopping_patience=1,
        ),
        candidates=TEST_CANDIDATES,
    )


def test_fixed_candidate_parameter_counts() -> None:
    candidates = [
        ArchitectureCandidate("linear", (), 0.0, 0.001),
        ArchitectureCandidate("hidden8", (8,), 0.0, 0.001),
        ArchitectureCandidate("hidden16_8", (16, 8), 0.2, 0.001),
        ArchitectureCandidate("hidden32_16", (32, 16), 0.2, 0.001),
    ]

    assert [candidate_parameter_count(value) for value in candidates] == [
        240,
        276,
        508,
        1252,
    ]


def test_selection_uses_minimum_validation_nll_not_test_metrics() -> None:
    results = pd.DataFrame(
        {
            "candidate_id": ["low_validation", "low_test"],
            "best_validation_nll": [0.8, 1.2],
            "trainable_parameter_count": [500, 100],
            "weighted_test_nll": [999.0, 0.0],
        }
    )

    assert select_candidate_id(results) == "low_validation"


def test_validation_tie_prefers_fewer_parameters() -> None:
    results = pd.DataFrame(
        {
            "candidate_id": ["large", "small"],
            "best_validation_nll": [1.0, 1.0 + 0.5e-8],
            "trainable_parameter_count": [508, 240],
        }
    )

    assert select_candidate_id(results) == "small"


def test_only_selected_candidate_produces_outer_test_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _synthetic_dataset()
    actual_predict = search_module._predict_test_rows
    prediction_calls: list[int] = []

    def recording_predict(*args, **kwargs):
        prediction_calls.append(int(kwargs["fold_number"]))
        return actual_predict(*args, **kwargs)

    monkeypatch.setattr(
        search_module,
        "_predict_test_rows",
        recording_predict,
    )
    result = _run_small_search(dataset, tmp_path)

    assert prediction_calls == [1, 2]
    assert result.architecture_search.groupby("fold_number")[
        "selected_for_fold"
    ].sum().eq(1).all()
    for fold_number, predictions in result.oof_predictions.groupby(
        "fold_number"
    ):
        selected_id = result.fold_metrics.loc[
            result.fold_metrics["fold_number"].eq(fold_number),
            "selected_candidate_id",
        ].iloc[0]
        assert predictions["selected_candidate_id"].eq(selected_id).all()


def test_selected_oof_contains_every_landmark_exactly_once(
    tmp_path: Path,
) -> None:
    dataset = _synthetic_dataset()
    result = _run_small_search(dataset, tmp_path)
    predictions = result.oof_predictions

    validate_selected_oof_predictions(dataset, predictions)
    assert len(predictions) == len(dataset)
    assert not predictions.duplicated(
        ["battery_id", "prediction_cycle"]
    ).any()

    duplicate = pd.concat(
        [predictions, predictions.iloc[[0]]], ignore_index=True
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_selected_oof_predictions(dataset, duplicate)
    with pytest.raises(ValueError, match="missing"):
        validate_selected_oof_predictions(dataset, predictions.iloc[:-1])


def test_search_is_deterministic_and_fold_splits_are_disjoint(
    tmp_path: Path,
) -> None:
    dataset = _synthetic_dataset()
    first = _run_small_search(dataset, tmp_path / "first")
    second = _run_small_search(dataset, tmp_path / "second")

    assert first.folds == second.folds
    assert first.fold_metrics["selected_candidate_id"].tolist() == (
        second.fold_metrics["selected_candidate_id"].tolist()
    )
    assert np.allclose(
        first.architecture_search["best_validation_nll"],
        second.architecture_search["best_validation_nll"],
        rtol=0.0,
        atol=0.0,
    )
    for fold in first.folds:
        train = set(fold.train_battery_ids)
        validation = set(fold.validation_battery_ids)
        test = set(fold.test_battery_ids)
        assert train.isdisjoint(validation)
        assert train.isdisjoint(test)
        assert validation.isdisjoint(test)


def test_selected_fold_artifacts_are_written_separately(
    tmp_path: Path,
) -> None:
    result = _run_small_search(_synthetic_dataset(), tmp_path)

    assert len(result.selected_checkpoint_paths) == 2
    for paths in zip(
        result.selected_checkpoint_paths,
        result.selected_scaler_paths,
        result.selected_metadata_paths,
        result.selected_history_paths,
    ):
        assert all(path.exists() for path in paths)
        assert all("neural_survival" not in path.name for path in paths)
