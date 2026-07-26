from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.ml import search_protocol_aware_neural_survival as search_module
from pipeline.ml.build_survival_dataset import FEATURE_COLUMNS
from pipeline.ml.search_protocol_aware_neural_survival import (
    CORE_FEATURE_SET,
    CORE_PLUS_PROTOCOL_FEATURE_SET,
    PROTOCOL_NEURAL_CANDIDATES,
    ProtocolNeuralCandidate,
    ProtocolPreprocessor,
    ProtocolSearchHooks,
    fit_protocol_preprocessor,
    run_protocol_aware_search,
    select_candidate_id,
    validate_selected_oof_predictions,
)
from pipeline.ml.train_neural_survival import TrainingConfig, make_grouped_folds


def _synthetic_dataset() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for battery_number in range(10):
        battery_id = f"A{battery_number:02d}"
        event_observed = battery_number < 4
        for landmark_number in range(2):
            row: dict[str, object] = {
                "battery_id": battery_id,
                "experiment_group": f"group_{battery_number}",
                "termination_type": "capacity_threshold",
                "ambient_temperature_c": float(20 + battery_number),
                "discharge_current_a": float(1 + battery_number % 3),
                "cutoff_voltage_v": float(2.0 + (battery_number % 2) * 0.2),
                "discharge_profile_type": (
                    "constant_current" if battery_number < 8 else "square_wave"
                ),
                "prediction_cycle": 5 * (landmark_number + 1),
                "event_cycle": np.nan,
                "censor_cycle": np.nan,
                "event_observed": event_observed,
                "remaining_observed_duration": 30 + battery_number,
                "sample_weight": 0.5,
                "endpoint_definition": "relative_capacity_le_80pct_early_baseline",
                "validation_rule": "rule_two_of_next_three",
            }
            for feature_number, feature_name in enumerate(FEATURE_COLUMNS):
                row[feature_name] = (
                    battery_number
                    + landmark_number / 10
                    + feature_number / 100
                )
            rows.append(row)
    return pd.DataFrame(rows)


def test_train_only_numeric_imputation_scaling_and_missing_indicators() -> None:
    dataset = _synthetic_dataset()
    dataset.loc[dataset["battery_id"].eq("A00"), "ambient_temperature_c"] = np.nan
    train_ids = ["A00", "A01", "A02", "A03"]
    preprocessor = fit_protocol_preprocessor(
        dataset,
        train_ids,
        feature_set=CORE_PLUS_PROTOCOL_FEATURE_SET,
    )

    train_values = dataset.loc[
        dataset["battery_id"].isin(train_ids), "ambient_temperature_c"
    ]
    assert preprocessor.numeric_medians["ambient_temperature_c"] == pytest.approx(
        train_values.median()
    )
    assert "ambient_temperature_c__missing" in preprocessor.transformed_feature_order
    assert preprocessor.metadata()["validation_test_values_used_for_fit"] is False

    test_rows = dataset.loc[dataset["battery_id"].eq("A09")].copy()
    test_rows.loc[:, "ambient_temperature_c"] = 10_000.0
    transformed = preprocessor.transform(test_rows)
    assert transformed.shape[1] == 18
    assert np.isfinite(transformed.to_numpy()).all()
    assert preprocessor.metadata()["fit_battery_ids"] == sorted(train_ids)


def test_train_only_categorical_vocabulary_and_unseen_category_handling() -> None:
    dataset = _synthetic_dataset()
    train_rows = dataset.loc[dataset["battery_id"].isin(["A00", "A01"])]
    preprocessor = ProtocolPreprocessor(CORE_PLUS_PROTOCOL_FEATURE_SET).fit(
        train_rows
    )
    test_rows = dataset.loc[dataset["battery_id"].eq("A09")].copy()
    test_rows.loc[:, "discharge_profile_type"] = "new_test_protocol"

    transformed = preprocessor.transform(test_rows)
    assert preprocessor.categorical_vocabulary["discharge_profile_type"] == [
        "constant_current"
    ]
    assert "discharge_profile_type=new_test_protocol" not in transformed.columns
    category_columns = [
        column
        for column in transformed.columns
        if column.startswith("discharge_profile_type=")
    ]
    assert np.isfinite(transformed[category_columns].to_numpy()).all()
    assert transformed[category_columns].to_numpy().sum() == 0.0


def test_core_feature_order_and_forbidden_features_are_excluded() -> None:
    dataset = _synthetic_dataset()
    preprocessor = fit_protocol_preprocessor(
        dataset,
        ["A00", "A01"],
        feature_set=CORE_FEATURE_SET,
    )
    assert preprocessor.input_feature_order == list(FEATURE_COLUMNS)
    assert preprocessor.transformed_feature_order == list(FEATURE_COLUMNS)
    assert not set(preprocessor.transformed_feature_order).intersection(
        {
            "battery_id",
            "experiment_group",
            "termination_type",
            "event_cycle",
            "censor_cycle",
            "event_observed",
            "rul_cycles_actual",
            "soh",
            "eol_flag",
            "life_stage",
        }
    )


def test_selection_tie_breaks_by_parameters_then_input_dimension_then_id() -> None:
    results = pd.DataFrame(
        {
            "candidate_id": ["large", "small_input", "small_id"],
            "best_validation_nll": [1.0, 1.0 + 0.5e-8, 1.0 + 0.5e-8],
            "trainable_parameter_count": [500, 240, 240],
            "transformed_input_dimension": [20, 18, 19],
        }
    )
    assert select_candidate_id(results) == "small_input"


def test_exact_grouped_fold_reuse_and_test_battery_partition() -> None:
    dataset = _synthetic_dataset()
    folds = make_grouped_folds(dataset, number_of_folds=2, validation_fraction=0.4)
    test_ids = [battery for fold in folds for battery in fold.test_battery_ids]
    assert len(test_ids) == len(set(test_ids)) == 10
    assert all(
        set(fold.train_battery_ids).isdisjoint(fold.test_battery_ids)
        and set(fold.validation_battery_ids).isdisjoint(fold.test_battery_ids)
        for fold in folds
    )


def _run_small_search(dataset: pd.DataFrame, output: Path):
    candidates = (
        ProtocolNeuralCandidate("core_small", CORE_FEATURE_SET, (8,), 0.2, 0.001),
        ProtocolNeuralCandidate(
            "protocol_small", CORE_PLUS_PROTOCOL_FEATURE_SET, (8,), 0.2, 0.001
        ),
    )
    return run_protocol_aware_search(
        dataset,
        model_directory=output / "models",
        candidate_results_path=output / "candidates.parquet",
        fold_metrics_path=output / "metrics.parquet",
        oof_predictions_path=output / "oof.parquet",
        config=TrainingConfig(
            number_of_folds=2,
            validation_fraction=0.4,
            maximum_epochs=2,
            early_stopping_patience=1,
        ),
        candidates=candidates,
    )


def test_validation_only_selection_and_oof_completeness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _synthetic_dataset()
    actual_predict = search_module._predict_test_rows
    test_prediction_calls: list[int] = []

    def recording_predict(*args, **kwargs):
        test_prediction_calls.append(int(kwargs["fold_number"]))
        return actual_predict(*args, **kwargs)

    monkeypatch.setattr(search_module, "_predict_test_rows", recording_predict)
    result = _run_small_search(dataset, tmp_path)

    assert test_prediction_calls == [1, 2]
    assert result.candidate_results.groupby("fold_number")[
        "selected_for_fold"
    ].sum().eq(1).all()
    validate_selected_oof_predictions(dataset, result.oof_predictions)
    assert len(result.oof_predictions) == len(dataset)
    assert not result.oof_predictions.duplicated(
        ["battery_id", "prediction_cycle"]
    ).any()
    assert result.oof_predictions["event_observed"].tolist() == dataset[
        "event_observed"
    ].tolist()
    assert result.oof_predictions["remaining_observed_duration"].tolist() == dataset[
        "remaining_observed_duration"
    ].tolist()


def test_search_is_deterministic_and_metadata_is_leakage_safe(tmp_path: Path) -> None:
    dataset = _synthetic_dataset()
    first = _run_small_search(dataset, tmp_path / "first")
    second = _run_small_search(dataset, tmp_path / "second")

    pd.testing.assert_frame_equal(first.candidate_results, second.candidate_results)
    pd.testing.assert_frame_equal(first.fold_metrics, second.fold_metrics)
    pd.testing.assert_frame_equal(first.oof_predictions, second.oof_predictions)
    for metadata_path in first.selected_metadata_paths:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["test_data_used_for_selection"] is False
        assert metadata["preprocessing"][
            "validation_test_values_used_for_fit"
        ] is False
        assert metadata["preprocessing"]["fit_battery_ids"]
        assert metadata["feature_names"] == metadata["preprocessing"][
            "transformed_feature_order"
        ]


def test_fixed_candidate_matrix_is_exact() -> None:
    assert [(c.candidate_id, c.feature_set, c.hidden_layers, c.dropout, c.learning_rate)
            for c in PROTOCOL_NEURAL_CANDIDATES] == [
        ("core_hidden8", CORE_FEATURE_SET, (8,), 0.2, 0.001),
        ("core_hidden16_8", CORE_FEATURE_SET, (16, 8), 0.2, 0.001),
        ("protocol_hidden8", CORE_PLUS_PROTOCOL_FEATURE_SET, (8,), 0.2, 0.001),
        ("protocol_hidden16_8", CORE_PLUS_PROTOCOL_FEATURE_SET, (16, 8), 0.2, 0.001),
    ]


def test_explicit_default_hooks_preserve_protocol_search_behavior(
    tmp_path: Path,
) -> None:
    dataset = _synthetic_dataset()
    candidates = (
        ProtocolNeuralCandidate("core_small", CORE_FEATURE_SET, (8,), 0.2, 0.001),
        ProtocolNeuralCandidate("protocol_small", CORE_PLUS_PROTOCOL_FEATURE_SET, (8,), 0.2, 0.001),
    )
    common = dict(
        config=TrainingConfig(number_of_folds=2, validation_fraction=0.4, maximum_epochs=2,
                              early_stopping_patience=1),
        candidates=candidates,
    )
    plain = run_protocol_aware_search(
        dataset, model_directory=tmp_path / "plain/models", candidate_results_path=tmp_path / "plain/candidates.parquet",
        fold_metrics_path=tmp_path / "plain/metrics.parquet", oof_predictions_path=tmp_path / "plain/oof.parquet",
        **common,
    )
    explicit = run_protocol_aware_search(
        dataset, model_directory=tmp_path / "explicit/models", candidate_results_path=tmp_path / "explicit/candidates.parquet",
        fold_metrics_path=tmp_path / "explicit/metrics.parquet", oof_predictions_path=tmp_path / "explicit/oof.parquet",
        hooks=ProtocolSearchHooks(), **common,
    )
    pd.testing.assert_frame_equal(plain.candidate_results, explicit.candidate_results)
    pd.testing.assert_frame_equal(plain.fold_metrics, explicit.fold_metrics)
    pd.testing.assert_frame_equal(plain.oof_predictions, explicit.oof_predictions)
