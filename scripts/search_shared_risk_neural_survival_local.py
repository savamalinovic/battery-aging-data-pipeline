"""Run the structured shared-risk neural survival experiment locally."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/nasa-battery-matplotlib-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pipeline.ml.search_shared_risk_neural_survival import (
    SHARED_RISK_CANDIDATES, run_shared_risk_search,
)
from pipeline.ml.train_neural_survival import RANDOM_SEED, TrainingConfig
from scripts import search_protocol_aware_neural_survival_local as report_tools


def _scalar_risk_plot(predictions: pd.DataFrame, landmarks: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    event_ids = landmarks.groupby("battery_id")["event_observed"].first()
    for battery_id in event_ids.index[event_ids.astype(bool)]:
        rows = predictions.loc[predictions["battery_id"].eq(battery_id)].sort_values("prediction_cycle")
        ax.plot(rows["prediction_cycle"], rows["predicted_scalar_risk_score"], marker="o", linewidth=1.1, label=battery_id)
    ax.set(title="Shared scalar risk through cycles: event batteries", xlabel="Prediction cycle", ylabel="Scalar risk score")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(output / "scalar_risk_score_through_cycles.png", dpi=160); plt.close(fig)


def _parameter_plot(candidates: pd.DataFrame, output: Path) -> None:
    summary = candidates.groupby("candidate_id", as_index=False)["trainable_parameter_count"].mean()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(summary["candidate_id"], summary["trainable_parameter_count"], color="#2878B5")
    ax.set(title="Shared-risk trainable parameter count", ylabel="Parameters")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout(); fig.savefig(output / "parameter_count_comparison.png", dpi=160); plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet")
    parser.add_argument("--candidate-results-path", type=Path, default=PROJECT_ROOT / "data/ml/shared_risk_candidate_results.parquet")
    parser.add_argument("--selected-fold-metrics-path", type=Path, default=PROJECT_ROOT / "data/ml/shared_risk_selected_fold_metrics.parquet")
    parser.add_argument("--selected-oof-path", type=Path, default=PROJECT_ROOT / "data/ml/shared_risk_selected_oof_predictions.parquet")
    parser.add_argument("--model-directory", type=Path, default=PROJECT_ROOT / "models/neural_survival_shared_risk_selected")
    parser.add_argument("--plot-directory", type=Path, default=PROJECT_ROOT / "docs/images/ml_shared_risk_neural_survival")
    parser.add_argument("--report-path", type=Path, default=PROJECT_ROOT / "docs/ml_shared_risk_neural_survival.md")
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--maximum-epochs", type=int, default=500)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    landmarks = pd.read_parquet(args.dataset_path)
    config = TrainingConfig(random_seed=args.random_seed, maximum_epochs=args.maximum_epochs,
                            early_stopping_patience=args.early_stopping_patience)
    result = run_shared_risk_search(landmarks, model_directory=args.model_directory,
        candidate_results_path=args.candidate_results_path, fold_metrics_path=args.selected_fold_metrics_path,
        oof_predictions_path=args.selected_oof_path, config=config, candidates=SHARED_RISK_CANDIDATES)
    previous_oof = pd.read_parquet(PROJECT_ROOT / "data/ml/neural_survival_selected_oof_predictions.parquet")
    previous_metrics = pd.read_parquet(PROJECT_ROOT / "data/ml/neural_survival_selected_fold_metrics.parquet")
    baseline_oof = pd.read_parquet(PROJECT_ROOT / "data/ml/survival_baseline_oof_predictions.parquet")
    baseline_comparison = pd.read_parquet(PROJECT_ROOT / "data/ml/survival_model_comparison.parquet")

    # Reuse the established evaluation definitions and plotting/report helpers.
    tools = report_tools
    tools.PROTOCOL_MODEL = "shared_risk_selected_neural"
    tools.DISPLAY_NAMES[tools.PROTOCOL_MODEL] = "Shared-risk neural"
    tools.COLORS[tools.PROTOCOL_MODEL] = "#2878B5"
    tools.MODEL_ORDER = (tools.PROTOCOL_MODEL, tools.PREVIOUS_MODEL, tools.LINEAR_MODEL, tools.NONPARAMETRIC_MODEL)
    tools.PROTOCOL_NEURAL_CANDIDATES = SHARED_RISK_CANDIDATES
    tools.PLOT_DIRECTORY = args.plot_directory
    tools.REPORT_PATH = args.report_path
    frames = tools._model_prediction_frames(result.oof_predictions, previous_oof, baseline_oof)
    folds = tools._verify_fold_reuse(landmarks, frames, config)
    comparison = tools._comparison_frame(landmarks, frames, previous_metrics, baseline_comparison,
                                          result.fold_metrics, folds)
    battery_metrics, saturation = tools._trajectory_metrics(frames, landmarks)
    args.plot_directory.mkdir(parents=True, exist_ok=True)
    tools._configure_plots(); tools._plot_validation_nll(result.candidate_results)
    tools._plot_selected_candidate(result.candidate_results); tools._plot_outer_nll(comparison)
    tools._plot_event_mae(comparison); tools._plot_brier(comparison)
    tools._plot_fold4_predicted_actual(frames, landmarks); tools._plot_protocol_vs_previous(frames, landmarks)
    _parameter_plot(result.candidate_results, args.plot_directory)
    _scalar_risk_plot(result.oof_predictions, landmarks, args.plot_directory)
    tools._write_report(landmarks=landmarks, result=result, comparison=comparison,
        battery_metrics=battery_metrics, saturation=saturation, previous_metrics=previous_metrics, frames=frames)
    report = args.report_path.read_text(encoding="utf-8").replace("protocol-aware", "shared-risk").replace("Protocol-aware", "Shared-risk")
    report = report.replace("models/neural_survival_protocol_selected", "models/neural_survival_shared_risk_selected")
    report = report.replace("images/ml_protocol_aware_neural_survival", "images/ml_shared_risk_neural_survival")
    report = report.replace("Shared-risk feature sets", "Protocol feature sets")
    report = report.replace("Protocol-feature helped", "Protocol features helped")
    event_ids = landmarks.groupby("battery_id")["event_observed"].first()
    rises = []
    for battery_id in event_ids.index[event_ids.astype(bool)]:
        values = result.oof_predictions.loc[result.oof_predictions["battery_id"].eq(battery_id)].sort_values("prediction_cycle")["predicted_scalar_risk_score"].to_numpy(float)
        if len(values) > 1:
            rises.append(values[-1] > values[0])
    report += """

## Shared-risk structure and scalar-risk diagnostic

Each fitted model uses an MLP encoder followed by a bias-free scalar risk
head. Its 20 final hazard logits are `baseline_logit[j] + scalar_risk_score`;
the baseline logits were initialized independently in each fold from weighted,
training-only nonparametric interval hazards and remained trainable. Thus a
higher scalar score increases every interval hazard, while preserving a single
shared ordering of risk across time intervals.

The scalar risk rose from the first to final available landmark in
%d/%d event batteries. This is descriptive post-hoc trajectory evidence, not
a selection criterion or a calibration claim.

![Parameter count](images/ml_shared_risk_neural_survival/parameter_count_comparison.png)

![Scalar risk trajectories](images/ml_shared_risk_neural_survival/scalar_risk_score_through_cycles.png)
""" % (sum(rises), len(rises))
    args.report_path.write_text(report, encoding="utf-8")
    print(result.fold_metrics[["fold_number", "selected_candidate_id", "selected_feature_set", "weighted_test_nll"]].to_string(index=False))


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    main()
