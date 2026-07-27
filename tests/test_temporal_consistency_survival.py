"""Unit contracts for training-only temporal consistency regularization."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from pipeline.ml import search_protocol_aware_neural_survival as protocol_module
from pipeline.ml.compare_survival_baselines import (
    LINEAR_MODEL,
    NONPARAMETRIC_MODEL,
)
from pipeline.ml.search_shared_risk_neural_survival import SharedRiskCandidate, run_shared_risk_search
from pipeline.ml.temporal_consistency_survival import (
    run_temporal_consistency_search,
    select_temporal_lambda,
    temporal_consistency_penalty,
    temporal_pair_table,
)
from pipeline.ml.train_neural_survival import TrainingConfig, make_grouped_folds
from scripts.search_temporal_consistency_survival_local import (
    BASE_COMPARISON_MODEL_ORDER,
    MODEL_ORDER,
    PLOT_CONFIGURATION,
    TEMPORAL_MODEL,
    _assert_artifact_match,
    _conclusion,
    _markdown_table,
    _report,
)
from scripts.search_protocol_aware_neural_survival_local import PREVIOUS_MODEL


def _rows() -> pd.DataFrame:
    # Deliberately interleaved batteries and reverse input order.
    return pd.DataFrame({"battery_id": ["B", "A", "B", "A", "C"],
        "prediction_cycle": [20, 20, 10, 10, 10],
        "relative_capacity": [0.91, 0.80, 0.92, 0.90, 0.95]})


def test_pairs_are_within_battery_and_sorted_by_prediction_cycle() -> None:
    pairs = temporal_pair_table(_rows())
    assert pairs[["battery_id", "earlier_prediction_cycle", "later_prediction_cycle"]].to_dict("records") == [
        {"battery_id": "A", "earlier_prediction_cycle": 10, "later_prediction_cycle": 20},
        {"battery_id": "B", "earlier_prediction_cycle": 10, "later_prediction_cycle": 20},
    ]
    assert (pairs["later_prediction_cycle"] > pairs["earlier_prediction_cycle"]).all()


def test_only_degradation_eligible_pairs_and_exact_penalty() -> None:
    rows = _rows()
    # C has no adjacent row; A/B are eligible because capacity decreases.
    risk = torch.tensor([1.0, 3.0, 2.0, 1.0, 7.0], requires_grad=True)
    # A: relu(1 - 3)^2 = 0; B: relu(2 - 1)^2 = 1; equal battery mean = .5
    value = temporal_consistency_penalty(risk, rows)
    torch.testing.assert_close(value, torch.tensor(0.5))
    value.backward()
    assert risk.grad is not None and risk.grad.abs().sum() > 0


def test_equal_battery_weighting_and_no_pair_differentiable_zero() -> None:
    rows = pd.DataFrame({"battery_id": ["long", "long", "long", "short", "short"],
        "prediction_cycle": [1, 2, 3, 1, 2], "relative_capacity": [.9, .8, .7, .9, .8]})
    # long penalties 1 and 9 -> mean 5; short penalty 1 -> mean 1; total mean 3
    risk = torch.tensor([3., 2., -1., 2., 1.], requires_grad=True)
    torch.testing.assert_close(temporal_consistency_penalty(risk, rows), torch.tensor(3.0))
    one = pd.DataFrame({"battery_id": ["x"], "prediction_cycle": [1], "relative_capacity": [.9]})
    scalar = torch.tensor([2.0], requires_grad=True); zero = temporal_consistency_penalty(scalar, one)
    assert zero.item() == 0.0; zero.backward(); assert scalar.grad.item() == 0.0


def test_lambda_selection_uses_validation_nll_and_smaller_lambda_tie_break() -> None:
    candidates = pd.DataFrame({"temporal_lambda": [1.0, 0.1, 0.01, 0.0],
        "best_validation_nll": [0.3, 0.2 + 1e-9, 0.2, 0.9],
        "outer_test_nll": [0.0, 0.0, 999.0, 0.0]})
    assert select_temporal_lambda(candidates) == 0.01


def test_ineligible_capacity_increase_does_not_enter_penalty() -> None:
    rows = pd.DataFrame({"battery_id": ["A", "A"], "prediction_cycle": [1, 2], "relative_capacity": [.8, .9]})
    assert temporal_pair_table(rows).empty
    risk = torch.tensor([5., 0.], requires_grad=True)
    assert temporal_consistency_penalty(risk, rows).item() == 0.0


def test_base_comparison_adds_shared_risk_separately() -> None:
    assert BASE_COMPARISON_MODEL_ORDER == (
        TEMPORAL_MODEL,
        PREVIOUS_MODEL,
        LINEAR_MODEL,
        NONPARAMETRIC_MODEL,
    )
    assert "shared_risk_selected_neural" not in BASE_COMPARISON_MODEL_ORDER


def test_five_model_comparison_lists_every_expected_model_once() -> None:
    assert MODEL_ORDER == (
        TEMPORAL_MODEL,
        "shared_risk_selected_neural",
        PREVIOUS_MODEL,
        LINEAR_MODEL,
        NONPARAMETRIC_MODEL,
    )
    assert len(PLOT_CONFIGURATION.model_order) == len(set(PLOT_CONFIGURATION.model_order)) == 5


def test_temporal_runner_has_no_protocol_plotting_global_mutation() -> None:
    import scripts.search_protocol_aware_neural_survival_local as protocol_runner
    import scripts.search_temporal_consistency_survival_local as temporal_runner

    before = (
        protocol_runner.PLOT_DIRECTORY,
        protocol_runner.PROTOCOL_MODEL,
        protocol_runner.MODEL_ORDER,
        protocol_runner.DISPLAY_NAMES.copy(),
        protocol_runner.COLORS.copy(),
    )
    assert not hasattr(temporal_runner, "evaluation")
    assert protocol_runner.PLOT_DIRECTORY == before[0]
    assert protocol_runner.PROTOCOL_MODEL == before[1]
    assert protocol_runner.MODEL_ORDER == before[2]
    assert protocol_runner.DISPLAY_NAMES == before[3]
    assert protocol_runner.COLORS == before[4]


def test_markdown_report_table_does_not_require_optional_tabulate() -> None:
    table = _markdown_table(pd.DataFrame({"name": ["a|b"], "value": [1.25]}))
    assert "a\\|b" in table
    assert "1.2500" in table


def test_report_conclusion_and_corrected_heading_are_explicit() -> None:
    conclusion = _conclusion()
    assert "selected in 3 of 5 folds" in conclusion
    assert "did not improve aggregate outer-test NLL or RUL MAE" in conclusion
    assert "effectively unchanged" in conclusion
    assert "marginally" in conclusion
    assert "exploratory negative result" in conclusion
    assert "original shared-risk discrete-time neural survival model remains the selected neural model" in conclusion
    assert "does not replace the neural network with the linear baseline" in conclusion
    assert "No additional architecture or regularization tuning should use these same outer-test folds" in conclusion
    assert "## Five-model comparison" not in conclusion  # Heading is supplied by _report.


def test_report_generation_uses_five_model_heading(tmp_path) -> None:
    result = SimpleNamespace(
        fold_metrics=pd.DataFrame({
            "fold_number": [1], "selected_lambda_id": ["lambda_0"], "selected_temporal_lambda": [0.0],
            "selected_candidate_id": ["shared_core_hidden16_8"], "best_epoch": [1], "best_validation_nll": [1.0],
            "weighted_test_nll": [1.0], "event_landmark_mae_expected_rul": [2.0], "event_landmark_mae_median_rul": [3.0],
        }),
        reproduction=pd.DataFrame({"fold_number": [1], "maximum_oof_prediction_difference": [0.0], "maximum_fold_metric_difference": [0.0], "best_epoch_match": [True]}),
    )
    comparison = pd.DataFrame({"statistic": ["fold_mean"], "metric": ["weighted_test_nll"], "model": [TEMPORAL_MODEL]})
    destination = tmp_path / "report.md"
    _report(destination, result, comparison, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    report = destination.read_text()
    assert "## Five-model comparison" in report
    assert "## Four-model comparison" not in report


def test_frozen_model_selection_decision_records_architecture_and_lambda() -> None:
    decision = (Path(__file__).resolve().parents[1] / "docs/ml_neural_model_selection_decision.md").read_text()
    assert "lambda = 0" in decision
    assert "hidden layers **(16, 8)**" in decision
    assert "core causal battery-health features" in decision
    assert "PyTorch" in decision


def test_regenerated_artifact_comparison_is_exact_and_tolerance_bounded(tmp_path) -> None:
    existing = tmp_path / "existing.parquet"
    regenerated = tmp_path / "regenerated.parquet"
    frame = pd.DataFrame({"fold_number": [2, 1], "lambda_id": ["lambda_0", "lambda_001"], "metric": [1.0, 2.0]})
    frame.to_parquet(existing, index=False)
    frame.iloc[::-1].to_parquet(regenerated, index=False)
    _assert_artifact_match(existing, regenerated)
    changed = frame.copy()
    changed.loc[0, "metric"] += 2e-7
    changed.to_parquet(regenerated, index=False)
    with __import__("pytest").raises(RuntimeError, match="differs by"):
        _assert_artifact_match(existing, regenerated)


def _search_dataset() -> pd.DataFrame:
    rows = []
    for number in range(10):
        for landmark in range(2):
            row = {"battery_id": f"T{number:02d}", "experiment_group": "test", "termination_type": "capacity_threshold",
                "ambient_temperature_c": 20.0, "discharge_current_a": 1.0, "cutoff_voltage_v": 2.7,
                "discharge_profile_type": "constant_current", "prediction_cycle": 5 * (landmark + 1),
                "event_cycle": np.nan, "censor_cycle": np.nan, "event_observed": number < 4,
                "remaining_observed_duration": 30 + number, "sample_weight": .5,
                "endpoint_definition": "endpoint", "validation_rule": "rule", "relative_capacity": 1.0 - .01 * landmark}
            for index, feature in enumerate(protocol_module.FEATURE_COLUMNS): row[feature] = number + landmark / 10 + index / 100
            rows.append(row)
    return pd.DataFrame(rows)


def test_fold_reuse_lambda_zero_reproduction_oof_and_metadata(tmp_path) -> None:
    dataset = _search_dataset()
    config = TrainingConfig(number_of_folds=2, validation_fraction=.4, maximum_epochs=2, early_stopping_patience=1)
    shared = run_shared_risk_search(dataset, model_directory=tmp_path / "shared_models",
        candidate_results_path=tmp_path / "shared_candidates.parquet", fold_metrics_path=tmp_path / "shared_metrics.parquet",
        oof_predictions_path=tmp_path / "shared_oof.parquet", config=config,
        candidates=(SharedRiskCandidate("only", "core_features", (8,), .2, .001),))
    result = run_temporal_consistency_search(dataset, shared_candidate_results_path=tmp_path / "shared_candidates.parquet",
        shared_fold_metrics_path=tmp_path / "shared_metrics.parquet", shared_oof_predictions_path=tmp_path / "shared_oof.parquet",
        model_directory=tmp_path / "temporal_models", candidate_results_path=tmp_path / "candidates.parquet",
        fold_metrics_path=tmp_path / "metrics.parquet", oof_predictions_path=tmp_path / "oof.parquet", config=config)
    assert result.reproduction["maximum_oof_prediction_difference"].max() == 0.0
    assert result.reproduction["maximum_fold_metric_difference"].max() == 0.0
    assert result.reproduction["best_epoch_match"].all()
    assert not result.oof_predictions.duplicated(["battery_id", "prediction_cycle"]).any()
    expected = dataset.sort_values(["battery_id", "prediction_cycle"])[["event_observed", "remaining_observed_duration"]].reset_index(drop=True)
    observed = result.oof_predictions.sort_values(["battery_id", "prediction_cycle"])[["event_observed", "remaining_observed_duration"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, observed)
    assert result.folds == make_grouped_folds(dataset, number_of_folds=2, validation_fraction=.4, random_seed=config.random_seed)
    metadata = __import__("json").loads(result.selected_metadata_paths[0].read_text())
    assert metadata["temporal_regularization"]["selection_metric"] == "unregularized_validation_survival_nll"
    assert metadata["test_data_used_for_selection"] is False
