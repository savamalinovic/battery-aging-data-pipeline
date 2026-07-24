"""Fit leakage-safe survival baselines and compare them with saved neural OOF."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/nasa-battery-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.ml.compare_survival_baselines import (
    EVALUATION_GROUPS,
    LINEAR_MODEL,
    MODEL_NAMES,
    NEURAL_MODEL,
    NONPARAMETRIC_MODEL,
    run_baseline_comparison,
)
from pipeline.ml.train_neural_survival import TrainingConfig


LANDMARKS_PATH = PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet"
NEURAL_OOF_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_selected_oof_predictions.parquet"
)
NEURAL_FOLD_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_selected_fold_metrics.parquet"
)
OOF_PATH = PROJECT_ROOT / "data/ml/survival_baseline_oof_predictions.parquet"
FOLD_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/survival_baseline_fold_metrics.parquet"
)
COMPARISON_PATH = PROJECT_ROOT / "data/ml/survival_model_comparison.parquet"
PLOT_DIRECTORY = PROJECT_ROOT / "docs/images/ml_survival_baseline_comparison"
REPORT_PATH = PROJECT_ROOT / "docs/ml_survival_baseline_comparison.md"

DISPLAY_NAMES = {
    NONPARAMETRIC_MODEL: "Nonparametric hazard",
    LINEAR_MODEL: "Linear hazard",
    NEURAL_MODEL: "Selected neural",
}
COLORS = {
    NONPARAMETRIC_MODEL: "#5C677D",
    LINEAR_MODEL: "#E07A1F",
    NEURAL_MODEL: "#2878B5",
}


def _configure_plots() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "savefig.facecolor": "white",
        }
    )


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(
        PLOT_DIRECTORY / name,
        dpi=160,
        bbox_inches="tight",
        metadata={"Software": "nasa-battery-cloud-pipeline"},
    )
    plt.close(fig)


def _plot_fold_nll(comparison: pd.DataFrame) -> None:
    frame = comparison.loc[
        comparison["statistic"].eq("fold")
        & comparison["evaluation_group"].eq("all_batteries")
        & comparison["metric"].eq("weighted_test_nll")
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for model in MODEL_NAMES:
        subset = frame.loc[frame["model"].eq(model)].sort_values("fold_number")
        ax.plot(
            subset["fold_number"],
            subset["value"],
            marker="o",
            linewidth=1.8,
            color=COLORS[model],
            label=DISPLAY_NAMES[model],
        )
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("OOF fold")
    ax.set_ylabel("Weighted test NLL")
    ax.set_title("Exact grouped-fold test NLL")
    ax.legend()
    _save(fig, "fold_nll_by_model.png")


def _plot_event_mae(comparison: pd.DataFrame) -> None:
    metrics = (
        "event_landmark_expected_rul_mae",
        "event_landmark_median_rul_mae",
    )
    frame = comparison.loc[
        comparison["statistic"].eq("fold_mean")
        & comparison["evaluation_group"].eq("all_batteries")
        & comparison["metric"].isin(metrics)
    ]
    x = np.arange(len(MODEL_NAMES))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    for offset, metric in enumerate(metrics):
        values = [
            frame.loc[
                frame["model"].eq(model) & frame["metric"].eq(metric), "value"
            ].iloc[0]
            for model in MODEL_NAMES
        ]
        ax.bar(
            x + (offset - 0.5) * width,
            values,
            width,
            label="Expected RUL" if "expected" in metric else "Median RUL",
            color="#2878B5" if "expected" in metric else "#E07A1F",
        )
    ax.set_xticks(x, [DISPLAY_NAMES[model] for model in MODEL_NAMES])
    ax.set_ylabel("Fold-mean weighted MAE (cycles)")
    ax.set_title("Event-landmark RUL error")
    ax.legend()
    _save(fig, "event_rul_mae_by_model.png")


def _plot_predicted_actual(predictions: pd.DataFrame) -> None:
    event = predictions.loc[predictions["event_observed"].astype(bool)]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6), sharex=True, sharey=True)
    limits = (0, 205)
    for ax, model in zip(axes, MODEL_NAMES, strict=True):
        subset = event.loc[event["model"].eq(model)]
        ax.scatter(
            subset["remaining_observed_duration"],
            subset["predicted_restricted_expected_rul"],
            s=17,
            alpha=0.65,
            color=COLORS[model],
        )
        ax.plot(limits, limits, "--", color="#222222", linewidth=1)
        ax.set_title(DISPLAY_NAMES[model])
        ax.set_xlabel("Actual event RUL")
        ax.set_xlim(limits)
        ax.set_ylim(limits)
    axes[0].set_ylabel("Predicted restricted expected RUL")
    fig.suptitle("OOF predicted versus actual RUL (event landmarks only)")
    _save(fig, "predicted_vs_actual_event_rul_by_model.png")


def _plot_brier(comparison: pd.DataFrame) -> None:
    frame = comparison.loc[
        comparison["statistic"].eq("fold_mean")
        & comparison["evaluation_group"].eq("all_batteries")
        & comparison["metric"].eq("known_status_brier_score")
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for model in MODEL_NAMES:
        subset = frame.loc[frame["model"].eq(model)].sort_values("horizon_cycles")
        ax.plot(
            subset["horizon_cycles"],
            subset["value"],
            marker="o",
            linewidth=1.8,
            color=COLORS[model],
            label=DISPLAY_NAMES[model],
        )
    ax.set_xlabel("Horizon (cycles)")
    ax.set_ylabel("Fold-mean weighted Brier score")
    ax.set_title("Known-status horizon Brier score")
    ax.legend()
    _save(fig, "horizon_brier_score_by_model.png")


def _format_summary_table(comparison: pd.DataFrame, group: str) -> str:
    wanted = [
        "weighted_test_nll",
        "event_landmark_expected_rul_mae",
        "event_landmark_median_rul_mae",
        "event_landmark_expected_rul_bias",
        "event_landmark_median_rul_bias",
    ]
    frame = comparison.loc[
        comparison["evaluation_group"].eq(group)
        & comparison["statistic"].isin(["fold_mean", "fold_sample_sd"])
        & comparison["metric"].isin(wanted)
    ].copy()
    if group != "all_batteries":
        wanted = wanted[1:]
    lines = ["| Model | Metric | Fold mean | Fold sample SD |", "|---|---|---:|---:|"]
    for model in MODEL_NAMES:
        for metric in wanted:
            values = frame.loc[
                frame["model"].eq(model) & frame["metric"].eq(metric)
            ].set_index("statistic")["value"]
            lines.append(
                f"| {DISPLAY_NAMES[model]} | {metric} | "
                f"{values.get('fold_mean', np.nan):.4f} | "
                f"{values.get('fold_sample_sd', np.nan):.4f} |"
            )
    return "\n".join(lines)


def _format_brier_table(comparison: pd.DataFrame, group: str) -> str:
    frame = comparison.loc[
        comparison["evaluation_group"].eq(group)
        & comparison["statistic"].isin(["fold_mean", "fold_sample_sd"])
        & comparison["metric"].eq("known_status_brier_score")
    ]
    lines = [
        "| Model | Horizon | Fold mean | Fold sample SD |",
        "|---|---:|---:|---:|",
    ]
    for model in MODEL_NAMES:
        for horizon in (10, 20, 50, 100, 200):
            values = frame.loc[
                frame["model"].eq(model)
                & frame["horizon_cycles"].eq(horizon)
            ].set_index("statistic")["value"]
            lines.append(
                f"| {DISPLAY_NAMES[model]} | {horizon} | "
                f"{values.get('fold_mean', np.nan):.4f} | "
                f"{values.get('fold_sample_sd', np.nan):.4f} |"
            )
    return "\n".join(lines)


def _dominance_details(
    comparison: pd.DataFrame, predictions: pd.DataFrame, landmarks: pd.DataFrame
) -> tuple[str, str]:
    nll = comparison.loc[
        comparison["statistic"].eq("fold")
        & comparison["metric"].eq("weighted_test_nll")
    ]
    winners = (
        nll.loc[nll.groupby("fold_number")["value"].idxmin()]
        .sort_values("fold_number")
        .set_index("fold_number")["model"]
    )
    fold_text = ", ".join(
        f"fold {int(fold)}: {DISPLAY_NAMES[model]}"
        for fold, model in winners.items()
    )

    event = predictions.loc[predictions["event_observed"].astype(bool)].merge(
        landmarks.loc[:, ["battery_id", "prediction_cycle", "sample_weight"]],
        on=["battery_id", "prediction_cycle"],
        validate="many_to_one",
    )
    event["weighted_expected_absolute_error"] = (
        (
            event["predicted_restricted_expected_rul"]
            - event["remaining_observed_duration"]
        ).abs()
        * event["sample_weight"]
    )
    battery = (
        event.groupby(["model", "battery_id"], as_index=False)[
            "weighted_expected_absolute_error"
        ]
        .sum()
        .sort_values(["model", "weighted_expected_absolute_error"], ascending=[True, False])
    )
    parts = []
    for model in MODEL_NAMES:
        top = battery.loc[battery["model"].eq(model)].head(3)
        parts.append(
            f"{DISPLAY_NAMES[model]}: "
            + ", ".join(
                f"{row.battery_id} ({row.weighted_expected_absolute_error:.2f})"
                for row in top.itertuples()
            )
        )
    return fold_text, "; ".join(parts)


def _write_report(
    comparison: pd.DataFrame,
    predictions: pd.DataFrame,
    landmarks: pd.DataFrame,
) -> None:
    fold_winners, battery_details = _dominance_details(
        comparison, predictions, landmarks
    )
    report = f"""# Exploratory survival baseline comparison

## Scope and safeguards

This is an exploratory, leakage-safe out-of-fold comparison. It does not
change the target, cohort, landmark construction, health filtering, selected
neural results, dashboard, AWS code, or production pipeline. All models use
the exact grouped test-fold assignment returned by `make_grouped_folds()`.
The selected neural model is not retrained: its saved OOF predictions and
saved exact fold NLL are loaded unchanged.

The nonparametric model estimates weighted conditional 10-cycle hazards using
training landmarks only. Censored landmarks remain in each applicable risk
set but never enter event counts. The linear model uses the same 11 features,
`DiscreteTimeSurvivalMLP(hidden_layers=(), dropout=0)`, a scaler fit only on
training batteries, and validation-only early stopping.

**Censored follow-up is not actual RUL and is never used for censored-battery
MAE or bias.** Horizon Brier scores are known-status complete-case metrics:
rows censored at or before a horizon are excluded, so they are not
censoring-adjusted survival Brier scores.

Exact neural NLL is available only for complete saved test folds. The saved
neural OOF artifact has five cumulative horizons rather than all 20 interval
hazards, so an excluding-software-crash neural NLL cannot be reconstructed
without approximation and is intentionally not reported.

## Fold summary: all batteries

{_format_summary_table(comparison, "all_batteries")}

### Known-status horizon Brier scores

{_format_brier_table(comparison, "all_batteries")}

## Sensitivity summary: excluding software-crash batteries

{_format_summary_table(comparison, "excluding_software_crash")}

### Known-status horizon Brier scores excluding software crashes

{_format_brier_table(comparison, "excluding_software_crash")}

## Dominance diagnostics

Lowest exact test NLL by fold: {fold_winners}.

Largest battery contributions to weighted expected-RUL absolute error
(model-specific weighted error sums): {battery_details}.

The neural model does not beat both baselines consistently. Its fold-mean NLL
is lower than the linear baseline but higher than the nonparametric baseline,
and its event-RUL MAE is higher than the linear baseline. Fold 4 is especially
influential for the neural RUL conclusion: B0051 and B0045 are the two largest
neural expected-RUL error contributors and both are in fold 4. Neural RUL
performance is much closer to linear in folds 2 and 3 and is better in fold 5.

These small-fold results should not be read as proof of general superiority.
Fold variability, a few event batteries, and known-status complete-case
horizon evaluation can materially change rankings. Nothing here establishes
production readiness.

## Plots

![Fold NLL](images/ml_survival_baseline_comparison/fold_nll_by_model.png)

![Event RUL MAE](images/ml_survival_baseline_comparison/event_rul_mae_by_model.png)

![Predicted versus actual](images/ml_survival_baseline_comparison/predicted_vs_actual_event_rul_by_model.png)

![Horizon Brier](images/ml_survival_baseline_comparison/horizon_brier_score_by_model.png)
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maximum-epochs", type=int, default=500)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    landmarks = pd.read_parquet(LANDMARKS_PATH)
    neural_predictions = pd.read_parquet(NEURAL_OOF_PATH)
    neural_metrics = pd.read_parquet(NEURAL_FOLD_METRICS_PATH)
    config = TrainingConfig(
        maximum_epochs=args.maximum_epochs,
        early_stopping_patience=args.early_stopping_patience,
    )
    result = run_baseline_comparison(
        landmarks,
        neural_predictions,
        neural_metrics,
        linear_config=config,
    )
    OOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLOT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    result.oof_predictions.to_parquet(OOF_PATH, index=False)
    result.baseline_fold_metrics.to_parquet(FOLD_METRICS_PATH, index=False)
    result.model_comparison.to_parquet(COMPARISON_PATH, index=False)
    _configure_plots()
    _plot_fold_nll(result.model_comparison)
    _plot_event_mae(result.model_comparison)
    _plot_predicted_actual(result.oof_predictions)
    _plot_brier(result.model_comparison)
    _write_report(
        result.model_comparison, result.oof_predictions, landmarks
    )
    print(f"Wrote {OOF_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {FOLD_METRICS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {COMPARISON_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote plots to {PLOT_DIRECTORY.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
