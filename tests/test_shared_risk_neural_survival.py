"""Contracts specific to the structured shared-risk survival head."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline.ml.discrete_time_survival import logits_to_hazards, logits_to_survival
from pipeline.ml import search_protocol_aware_neural_survival as protocol_module
from pipeline.ml.search_shared_risk_neural_survival import (
    CORE_FEATURE_SET, CORE_PLUS_PROTOCOL_FEATURE_SET, SharedRiskCandidate,
    candidate_parameter_count, estimate_weighted_baseline_hazard_logits,
    fit_protocol_preprocessor, run_shared_risk_search, select_candidate_id,
)
from pipeline.ml.shared_risk_neural_survival import SharedRiskNeuralSurvivalMLP
from pipeline.ml.train_neural_survival import TrainingConfig, make_grouped_folds


def test_forward_shape_and_exact_shared_decomposition() -> None:
    model = SharedRiskNeuralSurvivalMLP(3, 20, (4,), 0.0)
    features = torch.randn(5, 3)
    logits = model(features)
    assert logits.shape == (5, 20)
    assert model.risk_head.bias is None
    torch.testing.assert_close(logits, model.scalar_risk_score(features)[:, None] + model.baseline_hazard_logits[None, :])


def test_larger_scalar_risk_increases_every_interval_hazard() -> None:
    model = SharedRiskNeuralSurvivalMLP(2, 20, (), 0.0)
    with torch.no_grad(): model.risk_head.weight.fill_(1.0)
    hazards = logits_to_hazards(model(torch.tensor([[0.0, 0.0], [2.0, 2.0]])))
    assert torch.all(hazards[1] > hazards[0])


def test_baselines_are_trainable_and_survival_is_bounded() -> None:
    model = SharedRiskNeuralSurvivalMLP(2, 20, (), 0.0)
    assert model.baseline_hazard_logits.requires_grad
    survival = logits_to_survival(model(torch.randn(4, 2)))
    assert torch.all((survival >= 0) & (survival <= 1))
    assert torch.all(survival[:, 1:] <= survival[:, :-1])


def _synthetic_dataset() -> pd.DataFrame:
    rows = []
    for battery_number in range(10):
        for landmark_number in range(2):
            row = {
                "battery_id": f"A{battery_number:02d}",
                "experiment_group": f"group_{battery_number}",
                "termination_type": "capacity_threshold",
                "ambient_temperature_c": float(20 + battery_number),
                "discharge_current_a": float(1 + battery_number % 3),
                "cutoff_voltage_v": float(2 + battery_number % 2 / 10),
                "discharge_profile_type": "constant_current" if battery_number < 8 else "square_wave",
                "prediction_cycle": 5 * (landmark_number + 1),
                "event_cycle": np.nan, "censor_cycle": np.nan,
                "event_observed": battery_number < 4,
                "remaining_observed_duration": 30 + battery_number,
                "sample_weight": 0.5,
                "endpoint_definition": "relative_capacity_le_80pct_early_baseline",
                "validation_rule": "rule_two_of_next_three",
            }
            for feature_number, name in enumerate(protocol_module.FEATURE_COLUMNS):
                row[name] = battery_number + landmark_number / 10 + feature_number / 100
            rows.append(row)
    return pd.DataFrame(rows)


def test_real_test_only_mutation_does_not_change_fold_training_baseline_or_preprocessing() -> None:
    dataset = _synthetic_dataset()
    fold = make_grouped_folds(dataset, number_of_folds=2, validation_fraction=.4)[0]
    train_ids = list(fold.train_battery_ids)
    test_mask = dataset["battery_id"].isin(fold.test_battery_ids)
    before_baseline = estimate_weighted_baseline_hazard_logits(
        dataset.loc[dataset["battery_id"].isin(train_ids)]
    )
    before_preprocessor = fit_protocol_preprocessor(dataset, train_ids, feature_set=CORE_PLUS_PROTOCOL_FEATURE_SET)
    mutated = dataset.copy()
    mutated.loc[test_mask, "remaining_observed_duration"] = 10
    mutated.loc[test_mask, "event_observed"] = True
    mutated.loc[test_mask, "sample_weight"] = 10_000.0
    mutated.loc[test_mask, "ambient_temperature_c"] = 99_999.0
    after_baseline = estimate_weighted_baseline_hazard_logits(
        mutated.loc[mutated["battery_id"].isin(train_ids)]
    )
    after_preprocessor = fit_protocol_preprocessor(mutated, train_ids, feature_set=CORE_PLUS_PROTOCOL_FEATURE_SET)
    np.testing.assert_array_equal(before_baseline, after_baseline)
    assert before_preprocessor.metadata() == after_preprocessor.metadata()


def test_parameter_count_and_validation_only_tie_break() -> None:
    candidate = SharedRiskCandidate("small", CORE_FEATURE_SET, (8,), 0.2, 0.001)
    assert candidate_parameter_count(candidate, transformed_input_dimension=11) == sum(
        parameter.numel() for parameter in SharedRiskNeuralSurvivalMLP(11, 20, (8,), .2).parameters())
    results = pd.DataFrame({"candidate_id": ["large", "small"], "best_validation_nll": [1., 1. + 1e-9],
                            "trainable_parameter_count": [100, 10], "transformed_input_dimension": [20, 11],
                            "test_nll": [0., 999.]})
    assert select_candidate_id(results) == "small"


def _run_small_search(dataset: pd.DataFrame, output: Path):
    candidates = (
        SharedRiskCandidate("shared_core", CORE_FEATURE_SET, (8,), .2, .001),
        SharedRiskCandidate("shared_protocol", CORE_PLUS_PROTOCOL_FEATURE_SET, (8,), .2, .001),
    )
    return run_shared_risk_search(
        dataset, model_directory=output / "models", candidate_results_path=output / "candidates.parquet",
        fold_metrics_path=output / "metrics.parquet", oof_predictions_path=output / "oof.parquet",
        config=TrainingConfig(number_of_folds=2, validation_fraction=.4, maximum_epochs=2,
                              early_stopping_patience=1), candidates=candidates,
    )


def test_shared_search_end_to_end_is_deterministic_and_leakage_safe(tmp_path: Path) -> None:
    dataset = _synthetic_dataset()
    module_state = {name: id(value) for name, value in vars(protocol_module).items()}
    first = _run_small_search(dataset, tmp_path / "first")
    second = _run_small_search(dataset, tmp_path / "second")
    assert module_state == {name: id(value) for name, value in vars(protocol_module).items()}
    pd.testing.assert_frame_equal(first.candidate_results, second.candidate_results)
    pd.testing.assert_frame_equal(first.fold_metrics, second.fold_metrics)
    pd.testing.assert_frame_equal(first.oof_predictions, second.oof_predictions)
    assert first.candidate_results.groupby("fold_number")["selected_for_fold"].sum().eq(1).all()
    assert not first.oof_predictions.duplicated(["battery_id", "prediction_cycle"]).any()
    assert len(first.oof_predictions) == len(dataset)
    observed = first.oof_predictions.sort_values(["battery_id", "prediction_cycle"]).reset_index(drop=True)
    expected = dataset.sort_values(["battery_id", "prediction_cycle"]).reset_index(drop=True)
    for column in ("event_observed", "remaining_observed_duration"):
        assert observed[column].tolist() == expected[column].tolist()
    for fold in first.folds:
        assert not set(fold.train_battery_ids) & set(fold.validation_battery_ids)
        assert not set(fold.train_battery_ids) & set(fold.test_battery_ids)
        assert not set(fold.validation_battery_ids) & set(fold.test_battery_ids)
    for path, fold in zip(first.selected_metadata_paths, first.folds, strict=True):
        metadata = json.loads(path.read_text())
        assert metadata["test_data_used_for_selection"] is False
        assert metadata["preprocessing"]["fit_battery_ids"] == sorted(fold.train_battery_ids)
        baseline = metadata["baseline_hazard_initialization"]["initial_baseline_hazard_logits"]
        expected_baseline = estimate_weighted_baseline_hazard_logits(
            dataset.loc[dataset["battery_id"].isin(fold.train_battery_ids)]
        )
        np.testing.assert_allclose(baseline, expected_baseline, atol=0, rtol=0)

    # A fold's held-out rows may change its post-selection test metrics, but
    # must not change its preprocessing, baseline initialization, or choice.
    held_out = first.folds[0]
    mutated = dataset.copy()
    mask = mutated["battery_id"].isin(held_out.test_battery_ids)
    mutated.loc[mask, "ambient_temperature_c"] = 99_999.0
    mutated.loc[mask, "remaining_observed_duration"] = 10
    changed = _run_small_search(mutated, tmp_path / "mutated-test-only")
    before_fold = first.candidate_results.query("fold_number == 1").reset_index(drop=True)
    after_fold = changed.candidate_results.query("fold_number == 1").reset_index(drop=True)
    pd.testing.assert_frame_equal(before_fold, after_fold)
    before_metadata = json.loads(first.selected_metadata_paths[0].read_text())
    after_metadata = json.loads(changed.selected_metadata_paths[0].read_text())
    assert before_metadata["preprocessing"] == after_metadata["preprocessing"]
    assert before_metadata["baseline_hazard_initialization"] == after_metadata[
        "baseline_hazard_initialization"
    ]
