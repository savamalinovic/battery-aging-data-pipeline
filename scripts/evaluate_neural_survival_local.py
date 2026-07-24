"""Evaluate grouped out-of-fold neural survival predictions locally."""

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
os.environ.setdefault(
    "MPLCONFIGDIR", "/tmp/nasa-battery-matplotlib-cache"
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.ml.evaluate_neural_survival import (
    BATTERY_METRIC_COLUMNS,
    HORIZON_METRIC_COLUMNS,
    calculate_battery_metrics,
    calculate_group_comparison,
    calculate_horizon_metrics,
    join_oof_predictions,
)


LANDMARKS_PATH = (
    PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet"
)
PREDICTIONS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_oof_predictions.parquet"
)
FOLD_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_fold_metrics.parquet"
)
BATTERY_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_battery_metrics.parquet"
)
HORIZON_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_horizon_metrics.parquet"
)
TRAJECTORY_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_trajectory_metrics.parquet"
)
REPORT_PATH = PROJECT_ROOT / "docs/ml_neural_survival_evaluation.md"
PLOT_DIRECTORY = PROJECT_ROOT / "docs/images/ml_neural_survival"

COLORS = {
    "actual": "#202020",
    "expected": "#2878B5",
    "median": "#E07A1F",
    "lower_bound": "#5C677D",
    "all_batteries": "#2878B5",
    "excluding_software_crash": "#2A9D68",
}


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "axes.titlecolor": "#222222",
            "text.color": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "savefig.facecolor": "white",
        }
    )


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
        metadata={"Software": "nasa-battery-cloud-pipeline"},
    )
    plt.close(fig)


def _trajectory_filename(
    battery_id: str,
    event_observed: bool,
) -> str:
    status = "event" if event_observed else "censored"
    return f"battery_{battery_id.lower()}_{status}_trajectory.png"


def _plot_battery_trajectory(
    battery: pd.DataFrame,
    output_path: Path,
) -> None:
    battery = battery.sort_values("prediction_cycle")
    battery_id = str(battery["battery_id"].iloc[0])
    event_observed = bool(battery["event_observed"].iloc[0])
    fold_number = int(battery["fold_number"].iloc[0])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = battery["prediction_cycle"].to_numpy(dtype=float)
    ax.plot(
        x,
        battery["predicted_restricted_expected_rul"],
        color=COLORS["expected"],
        marker="o",
        linewidth=1.8,
        markersize=3.5,
        label="Predicted restricted expected RUL",
    )
    ax.plot(
        x,
        battery["predicted_median_rul"],
        color=COLORS["median"],
        marker="s",
        linewidth=1.6,
        markersize=3.2,
        label="Predicted median RUL",
    )
    if event_observed:
        ax.plot(
            x,
            battery["remaining_observed_duration"],
            color=COLORS["actual"],
            linewidth=2.2,
            label="Actual RUL",
        )
        status = "observed event"
    else:
        ax.plot(
            x,
            battery["remaining_observed_duration"],
            color=COLORS["lower_bound"],
            linewidth=2.0,
            linestyle="--",
            label="Observed follow-up lower bound (not actual RUL)",
        )
        status = "right censored"
    ax.set_title(
        f"{battery_id}: OOF RUL trajectory ({status}, fold {fold_number})"
    )
    ax.set_xlabel("Prediction cycle")
    ax.set_ylabel("Remaining cycles")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.75)
    ax.legend(loc="best")
    _save_figure(fig, output_path)


def _plot_predicted_vs_actual(
    trajectory: pd.DataFrame,
    output_path: Path,
) -> None:
    event_rows = trajectory.loc[trajectory["event_observed"].astype(bool)]
    actual = event_rows["remaining_observed_duration"].to_numpy(dtype=float)
    expected = event_rows[
        "predicted_restricted_expected_rul"
    ].to_numpy(dtype=float)
    median = event_rows["predicted_median_rul"].to_numpy(dtype=float)
    limits = (
        0.0,
        float(max(actual.max(), expected.max(), median.max()) * 1.04),
    )
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(
        actual,
        expected,
        s=30,
        alpha=0.72,
        color=COLORS["expected"],
        label="Restricted expected RUL",
    )
    ax.scatter(
        actual,
        median,
        s=28,
        alpha=0.62,
        marker="s",
        color=COLORS["median"],
        label="Median RUL",
    )
    ax.plot(
        limits,
        limits,
        color=COLORS["actual"],
        linestyle="--",
        linewidth=1.3,
        label="Perfect prediction",
    )
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xlabel("Actual remaining cycles (event landmarks only)")
    ax.set_ylabel("OOF predicted remaining cycles")
    ax.set_title("OOF predicted versus actual event-landmark RUL")
    ax.grid(True, alpha=0.75)
    ax.legend(loc="best")
    _save_figure(fig, output_path)


def _plot_absolute_error_by_battery(
    battery_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    event = battery_metrics.loc[
        battery_metrics["event_observed"].astype(bool)
    ].sort_values("expected_rul_mae")
    positions = np.arange(len(event))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(
        positions - width / 2,
        event["expected_rul_mae"],
        width,
        color=COLORS["expected"],
        label="Expected-RUL MAE",
    )
    ax.bar(
        positions + width / 2,
        event["median_rul_mae"],
        width,
        color=COLORS["median"],
        label="Median-RUL MAE",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(event["battery_id"], rotation=45, ha="right")
    ax.set_ylabel("Mean absolute error (cycles)")
    ax.set_title("OOF event-landmark absolute error by battery")
    ax.grid(True, axis="y", alpha=0.75)
    ax.legend(loc="upper left")
    _save_figure(fig, output_path)


def _plot_fold_metrics(
    fold_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    folds = fold_metrics["fold_number"].to_numpy(dtype=int)
    positions = np.arange(len(folds))
    width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].bar(
        positions,
        fold_metrics["weighted_test_nll"],
        color=COLORS["all_batteries"],
    )
    axes[0].set_xticks(positions, folds)
    axes[0].set_xlabel("Outer fold")
    axes[0].set_ylabel("Weighted test NLL")
    axes[0].set_title("Exploratory weighted test NLL")
    axes[0].grid(True, axis="y", alpha=0.75)

    axes[1].bar(
        positions - width / 2,
        fold_metrics["event_landmark_mae_expected_rul"],
        width,
        color=COLORS["expected"],
        label="Expected RUL",
    )
    axes[1].bar(
        positions + width / 2,
        fold_metrics["event_landmark_mae_median_rul"],
        width,
        color=COLORS["median"],
        label="Median RUL",
    )
    axes[1].set_xticks(positions, folds)
    axes[1].set_xlabel("Outer fold")
    axes[1].set_ylabel("Event-landmark MAE (cycles)")
    axes[1].set_title("Exploratory event-landmark RUL MAE")
    axes[1].grid(True, axis="y", alpha=0.75)
    axes[1].legend(loc="upper left")
    _save_figure(fig, output_path)


def _plot_horizon_brier(
    horizon_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for evaluation_group, label in (
        ("all_batteries", "All batteries"),
        (
            "excluding_software_crash",
            "Excluding software-crash batteries",
        ),
    ):
        subset = horizon_metrics.loc[
            horizon_metrics["evaluation_group"].eq(evaluation_group)
        ].sort_values("horizon_cycles")
        ax.plot(
            subset["horizon_cycles"],
            subset["weighted_brier_score"],
            marker="o",
            linewidth=2,
            color=COLORS[evaluation_group],
            label=label,
        )
    ax.set_xlabel("Prediction horizon (cycles)")
    ax.set_ylabel("Complete-case weighted Brier score")
    ax.set_title("Known-status complete-case OOF horizon Brier score")
    ax.set_xticks([10, 20, 50, 100, 200])
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.75)
    ax.legend(loc="best")
    _save_figure(fig, output_path)


def _plot_crash_sensitivity(
    comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    labels = ["All batteries", "No software crash"]
    positions = np.arange(2)
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))
    axes[0].bar(
        positions - width / 2,
        comparison["expected_rul_mae"],
        width,
        color=COLORS["expected"],
        label="Expected RUL",
    )
    axes[0].bar(
        positions + width / 2,
        comparison["median_rul_mae"],
        width,
        color=COLORS["median"],
        label="Median RUL",
    )
    axes[0].set_xticks(positions, labels, rotation=12)
    axes[0].set_ylabel("Event-landmark MAE (cycles)")
    axes[0].set_title("Crash-group sensitivity: RUL error")
    axes[0].grid(True, axis="y", alpha=0.75)
    axes[0].legend(loc="upper right")

    axes[1].bar(
        positions - width / 2,
        comparison["mean_horizon_brier_score"],
        width,
        color="#6A4C93",
        label="Mean complete-case horizon Brier",
    )
    axes[1].bar(
        positions + width / 2,
        comparison["mean_rul_decrease_fraction"],
        width,
        color="#2A9D68",
        label="Mean RUL decrease fraction",
    )
    axes[1].set_xticks(positions, labels, rotation=12)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Crash-group sensitivity: probability/trajectory")
    axes[1].grid(True, axis="y", alpha=0.75)
    axes[1].legend(loc="best")
    _save_figure(fig, output_path)


def generate_plots(
    trajectory: pd.DataFrame,
    battery_metrics: pd.DataFrame,
    horizon_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    output_directory: Path,
) -> list[Path]:
    """Generate deterministic per-battery and aggregate evaluation figures."""
    _configure_plot_style()
    output_directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for battery_id, battery in trajectory.groupby(
        "battery_id", sort=True
    ):
        event_observed = bool(battery["event_observed"].iloc[0])
        output_path = output_directory / _trajectory_filename(
            str(battery_id), event_observed
        )
        _plot_battery_trajectory(battery, output_path)
        paths.append(output_path)

    aggregate_plots = (
        (
            "predicted_vs_actual_event_rul.png",
            _plot_predicted_vs_actual,
            (trajectory,),
        ),
        (
            "absolute_error_by_battery.png",
            _plot_absolute_error_by_battery,
            (battery_metrics,),
        ),
        (
            "fold_metric_comparison.png",
            _plot_fold_metrics,
            (fold_metrics,),
        ),
        (
            "horizon_brier_score.png",
            _plot_horizon_brier,
            (horizon_metrics,),
        ),
        (
            "crash_group_sensitivity_comparison.png",
            _plot_crash_sensitivity,
            (comparison,),
        ),
    )
    for filename, plot_function, arguments in aggregate_plots:
        output_path = output_directory / filename
        plot_function(*arguments, output_path)
        paths.append(output_path)
    return paths


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"

    def display(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join(display(value) for value in values) + " |"
        )
    return "\n".join(lines)


def _display_battery_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "battery_id",
        "fold_number",
        "termination_type",
        "expected_rul_mae",
        "median_rul_mae",
        "expected_rul_bias",
        "median_rul_bias",
        "predicted_eol_expected_std",
        "predicted_eol_expected_range",
        "predicted_eol_median_std",
        "predicted_eol_median_range",
        "expected_rul_decrease_fraction",
        "median_rul_decrease_fraction",
        "rul_decrease_fraction",
        "trajectory_consistency_fraction",
        "landmark_count",
    ]
    return frame.loc[:, columns]


def write_report(
    trajectory: pd.DataFrame,
    battery_metrics: pd.DataFrame,
    horizon_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    plot_paths: list[Path],
    output_path: Path,
    plot_directory: Path,
) -> None:
    """Write an evidence-focused exploratory OOF evaluation report."""
    event_batteries = battery_metrics.loc[
        battery_metrics["event_observed"].astype(bool)
    ]
    no_crash_event_batteries = event_batteries.loc[
        ~event_batteries["termination_type"].eq("software_crash")
    ]
    censored_batteries = battery_metrics.loc[
        ~battery_metrics["event_observed"].astype(bool)
    ]
    b0051 = event_batteries.loc[
        event_batteries["battery_id"].eq("B0051")
    ]
    if b0051.empty:
        b0051_explanation = (
            "B0051 is absent from this evaluation input, so no B0051-specific "
            "effect can be quantified."
        )
    else:
        row = b0051.iloc[0]
        b0051_explanation = (
            f"B0051 has expected-RUL MAE {row['expected_rul_mae']:.2f} "
            f"cycles and median-RUL MAE {row['median_rul_mae']:.2f} cycles. "
            "Each event battery has approximately equal total landmark weight, "
            "so B0051 contributes about one tenth of the all-event aggregate "
            "and one half of its fold's two-event-battery RUL evaluation. Its "
            "large errors therefore move both the aggregate and fold results "
            "substantially."
        )
    relative_plot_directory = plot_directory.relative_to(output_path.parent)
    aggregate_names = [
        "predicted_vs_actual_event_rul.png",
        "absolute_error_by_battery.png",
        "fold_metric_comparison.png",
        "horizon_brier_score.png",
        "crash_group_sensitivity_comparison.png",
    ]
    per_battery_count = len(plot_paths) - len(aggregate_names)
    lines = [
        "# Exploratory neural survival OOF evaluation",
        "",
        "## What is being evaluated",
        "",
        "An out-of-fold (OOF) prediction is produced for a battery only by the "
        "outer-fold model that did not use that battery for training, scaler "
        "fitting, validation, or early stopping. These graphs are therefore "
        "honest grouped test predictions for the existing experiment rather "
        "than fitted values from a model that saw the same battery.",
        "",
        f"The validated one-to-one join contains **{len(trajectory)} "
        f"landmarks from {trajectory['battery_id'].nunique()} batteries**. "
        "Targets and predictions were joined only on `battery_id` and "
        "`prediction_cycle`; missing or duplicate rows are rejected.",
        "",
        "All metrics remain **exploratory**. No model was retrained, and no "
        "dashboard or AWS code was changed.",
        "",
        "## Event-battery metrics: all event batteries",
        "",
        "RUL errors are prediction minus observed RUL, so positive bias means "
        "the model predicts too many remaining cycles. Predicted-EOL standard "
        "deviation and range measure how stable the implied EOL cycle is over "
        "successive landmarks. Standard deviations use the population "
        "definition (`ddof=0`). `rul_decrease_fraction` is the fraction of "
        "successive expected/median RUL predictions that strictly decrease as "
        "prediction cycle increases. The legacy "
        "`trajectory_consistency_fraction` column is an identical "
        "backward-compatible alias; neither is a general trajectory guarantee "
        "or a predicted-EOL stability measure.",
        "",
        _markdown_table(_display_battery_metrics(event_batteries)),
        "",
        "## Event-battery metrics: excluding software-crash termination",
        "",
        _markdown_table(
            _display_battery_metrics(no_crash_event_batteries)
        ),
        "",
        "## Censored-battery predicted-EOL stability and RUL decrease",
        "",
        "Censored batteries have no known event time, so their actual EOL, RUL "
        "MAE, bias, and landmark RUL-error fields remain null. The model still "
        "produces expected and median predicted EOL cycles for every censored "
        "landmark. Their standard deviation and range below are the actual "
        "predicted-EOL stability diagnostics. The RUL decrease fractions are "
        "only monotonic-decrease diagnostics. Observed remaining follow-up is "
        "plotted as a **censoring lower bound**, never as actual RUL.",
        "",
        _markdown_table(
            censored_batteries.loc[
                :,
                [
                    "battery_id",
                    "fold_number",
                    "termination_type",
                    "predicted_eol_expected_std",
                    "predicted_eol_expected_range",
                    "predicted_eol_median_std",
                    "predicted_eol_median_range",
                    "expected_rul_decrease_fraction",
                    "median_rul_decrease_fraction",
                    "rul_decrease_fraction",
                    "trajectory_consistency_fraction",
                    "landmark_count",
                ],
            ]
        ),
        "",
        "## Known-status complete-case exploratory horizon metrics",
        "",
        "At each horizon, an observed event within the horizon is positive; a "
        "row observed beyond the horizon is negative. A censored row ending at "
        "or before the horizon is unknown and excluded. `sample_weight` is "
        "renormalized over the known rows for weighted Brier score, binary log "
        "loss, and ROC AUC. These are **known-status complete-case exploratory "
        "metrics**. No IPCW or other censoring adjustment is applied, so the "
        "reported weighted Brier score is not a standard censoring-adjusted "
        "survival Brier score. Complete-case exclusion can change the "
        "evaluated battery mix by horizon. ROC AUC is null if only one target "
        "class is known.",
        "",
        _markdown_table(
            horizon_metrics.loc[:, HORIZON_METRIC_COLUMNS]
        ),
        "",
        "## All-battery versus no-crash sensitivity",
        "",
        "RUL summaries below use event landmarks only with equal total weight "
        "per battery. Mean horizon Brier is the unweighted mean of the five "
        "known-status complete-case exploratory horizon Brier scores, not an "
        "IPCW survival Brier score.",
        "",
        _markdown_table(comparison),
        "",
        "### Why B0051 matters",
        "",
        b0051_explanation,
        "",
        "## Fold variability",
        "",
        _markdown_table(fold_metrics),
        "",
        "Only two event batteries occur in each outer test fold. Which two are "
        "held out can dominate the fold's RUL error, so dispersion between "
        "folds matters more than a single average. A mean can conceal a fold "
        "such as the one containing B0051.",
        "",
        "## Correlated landmarks",
        "",
        "The 368 rows are not 368 independent experiments. Landmarks from the "
        "same battery share the same physical cell, history, event/censor "
        "boundary, and model fold. The weights prevent long trajectories from "
        "dominating solely by row count, but weighting does not make repeated "
        "landmarks statistically independent. Battery-level sample size—27 "
        "batteries and 10 events—remains the relevant evidence limit.",
        "",
        "## Aggregate plots",
        "",
    ]
    for filename in aggregate_names:
        label = filename.removesuffix(".png").replace("_", " ").title()
        lines.extend(
            [
                f"### {label}",
                "",
                f"![{label}]({relative_plot_directory}/{filename})",
                "",
            ]
        )
    lines.extend(
        [
            "## Per-battery trajectory plots",
            "",
            f"Generated **{per_battery_count}** deterministic trajectory plots "
            f"under `{relative_plot_directory}/`: one for every event and "
            "censored battery.",
            "",
            _markdown_table(
                pd.DataFrame(
                    [
                        {
                            "battery_id": battery_id,
                            "event_observed": bool(
                                battery["event_observed"].iloc[0]
                            ),
                            "plot": _trajectory_filename(
                                str(battery_id),
                                bool(
                                    battery["event_observed"].iloc[0]
                                ),
                            ),
                        }
                        for battery_id, battery in trajectory.groupby(
                            "battery_id", sort=True
                        )
                    ]
                )
            ),
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--landmarks-path", type=Path, default=LANDMARKS_PATH
    )
    parser.add_argument(
        "--predictions-path", type=Path, default=PREDICTIONS_PATH
    )
    parser.add_argument(
        "--fold-metrics-path", type=Path, default=FOLD_METRICS_PATH
    )
    parser.add_argument(
        "--battery-metrics-path", type=Path, default=BATTERY_METRICS_PATH
    )
    parser.add_argument(
        "--horizon-metrics-path", type=Path, default=HORIZON_METRICS_PATH
    )
    parser.add_argument(
        "--trajectory-metrics-path",
        type=Path,
        default=TRAJECTORY_METRICS_PATH,
    )
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--plot-directory", type=Path, default=PLOT_DIRECTORY
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    landmarks = pd.read_parquet(args.landmarks_path)
    predictions = pd.read_parquet(args.predictions_path)
    fold_metrics = pd.read_parquet(args.fold_metrics_path)
    trajectory = join_oof_predictions(landmarks, predictions)
    battery_metrics = calculate_battery_metrics(trajectory)
    horizon_metrics = calculate_horizon_metrics(trajectory)
    comparison = calculate_group_comparison(
        trajectory, battery_metrics, horizon_metrics
    )

    for path in (
        args.battery_metrics_path,
        args.horizon_metrics_path,
        args.trajectory_metrics_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    battery_metrics.to_parquet(args.battery_metrics_path, index=False)
    horizon_metrics.to_parquet(args.horizon_metrics_path, index=False)
    trajectory.to_parquet(args.trajectory_metrics_path, index=False)
    plot_paths = generate_plots(
        trajectory,
        battery_metrics,
        horizon_metrics,
        fold_metrics,
        comparison,
        args.plot_directory,
    )
    write_report(
        trajectory,
        battery_metrics,
        horizon_metrics,
        fold_metrics,
        comparison,
        plot_paths,
        args.report_path,
        args.plot_directory,
    )
    print(
        f"Wrote {len(battery_metrics)} battery rows to "
        f"{args.battery_metrics_path}"
    )
    print(
        f"Wrote {len(horizon_metrics)} horizon rows to "
        f"{args.horizon_metrics_path}"
    )
    print(
        f"Wrote {len(trajectory)} trajectory rows to "
        f"{args.trajectory_metrics_path}"
    )
    print(f"Wrote {len(plot_paths)} plots to {args.plot_directory}")
    print(f"Wrote evaluation report to {args.report_path}")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
