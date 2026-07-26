"""Run the controlled protocol-aware neural survival experiment locally."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/nasa-battery-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.ml.compare_survival_baselines import (
    LINEAR_MODEL,
    NONPARAMETRIC_MODEL,
    calculate_fold_metrics,
    aggregate_comparison,
    expected_fold_assignment,
)
from pipeline.ml.evaluate_neural_survival import (
    calculate_battery_metrics,
    join_oof_predictions,
)
from pipeline.ml.search_protocol_aware_neural_survival import (
    CORE_FEATURE_SET,
    PROTOCOL_NEURAL_CANDIDATES,
    ProtocolNeuralSearchResult,
    run_protocol_aware_search,
)
from pipeline.ml.train_neural_survival import (
    EXPLORATORY_METRIC_SCOPE,
    RANDOM_SEED,
    TrainingConfig,
    make_grouped_folds,
)


LANDMARKS_PATH = PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet"
PREVIOUS_NEURAL_OOF_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_selected_oof_predictions.parquet"
)
PREVIOUS_NEURAL_FOLD_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_selected_fold_metrics.parquet"
)
BASELINE_OOF_PATH = PROJECT_ROOT / "data/ml/survival_baseline_oof_predictions.parquet"
MODEL_COMPARISON_PATH = PROJECT_ROOT / "data/ml/survival_model_comparison.parquet"

CANDIDATE_RESULTS_PATH = (
    PROJECT_ROOT / "data/ml/protocol_neural_candidate_results.parquet"
)
SELECTED_FOLD_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/protocol_neural_selected_fold_metrics.parquet"
)
SELECTED_OOF_PATH = (
    PROJECT_ROOT / "data/ml/protocol_neural_selected_oof_predictions.parquet"
)
MODEL_DIRECTORY = PROJECT_ROOT / "models/neural_survival_protocol_selected"
PLOT_DIRECTORY = PROJECT_ROOT / "docs/images/ml_protocol_aware_neural_survival"
REPORT_PATH = PROJECT_ROOT / "docs/ml_protocol_aware_neural_survival.md"

PROTOCOL_MODEL = "protocol_selected_neural"
PREVIOUS_MODEL = "previous_selected_neural"
MODEL_ORDER = (PROTOCOL_MODEL, PREVIOUS_MODEL, LINEAR_MODEL, NONPARAMETRIC_MODEL)
DISPLAY_NAMES = {
    PROTOCOL_MODEL: "Protocol-aware neural",
    PREVIOUS_MODEL: "Previous selected neural",
    LINEAR_MODEL: "Linear hazard baseline",
    NONPARAMETRIC_MODEL: "Nonparametric baseline",
}
COLORS = {
    PROTOCOL_MODEL: "#2878B5",
    PREVIOUS_MODEL: "#6A3D9A",
    LINEAR_MODEL: "#E07A1F",
    NONPARAMETRIC_MODEL: "#5C677D",
}
HORIZONS = (10, 20, 50, 100, 200)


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


def _save_plot(fig: plt.Figure, name: str) -> None:
    PLOT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        PLOT_DIRECTORY / name,
        dpi=160,
        bbox_inches="tight",
        metadata={"Software": "nasa-battery-cloud-pipeline"},
    )
    plt.close(fig)


def _model_prediction_frames(
    protocol_oof: pd.DataFrame,
    previous_oof: pd.DataFrame,
    baseline_oof: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    frames = {
        PROTOCOL_MODEL: protocol_oof.copy(),
        PREVIOUS_MODEL: previous_oof.copy(),
    }
    for model in (LINEAR_MODEL, NONPARAMETRIC_MODEL):
        subset = baseline_oof.loc[baseline_oof["model"].eq(model)].copy()
        if subset.empty:
            raise ValueError(f"baseline OOF predictions contain no {model} rows")
        frames[model] = subset
    return frames


def _nll_mapping_from_comparison(
    model_comparison: pd.DataFrame,
    model_name: str,
) -> dict[int, float]:
    frame = model_comparison.loc[
        model_comparison["model"].eq(model_name)
        & model_comparison["evaluation_group"].eq("all_batteries")
        & model_comparison["statistic"].eq("fold")
        & model_comparison["metric"].eq("weighted_test_nll")
    ]
    return {
        int(row.fold_number): float(row.value)
        for row in frame.itertuples(index=False)
    }


def _verify_fold_reuse(
    landmarks: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    config: TrainingConfig,
) -> list[object]:
    folds = make_grouped_folds(
        landmarks,
        number_of_folds=config.number_of_folds,
        validation_fraction=config.validation_fraction,
        random_seed=config.random_seed,
    )
    expected = expected_fold_assignment(folds)
    if len(expected) != landmarks["battery_id"].nunique():
        raise RuntimeError("grouped fold assignment does not cover all batteries")
    for model, predictions in frames.items():
        observed = (
            predictions.assign(battery_id=predictions["battery_id"].astype(str))
            .groupby("battery_id")["fold_number"]
            .nunique()
        )
        if (observed != 1).any():
            raise RuntimeError(f"{model} fold number is not constant per battery")
        actual = (
            predictions.assign(battery_id=predictions["battery_id"].astype(str))
            .groupby("battery_id")["fold_number"]
            .first()
            .astype(int)
            .to_dict()
        )
        if actual != expected:
            raise RuntimeError(f"{model} does not reuse make_grouped_folds()")
    return folds


def _comparison_frame(
    landmarks: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    previous_metrics: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    protocol_metrics: pd.DataFrame,
    folds: list[object],
) -> pd.DataFrame:
    nlls = {
        PROTOCOL_MODEL: protocol_metrics.set_index("fold_number")[
            "weighted_test_nll"
        ].astype(float).to_dict(),
        PREVIOUS_MODEL: previous_metrics.set_index("fold_number")[
            "weighted_test_nll"
        ].astype(float).to_dict(),
        LINEAR_MODEL: _nll_mapping_from_comparison(
            baseline_comparison, LINEAR_MODEL
        ),
        NONPARAMETRIC_MODEL: _nll_mapping_from_comparison(
            baseline_comparison, NONPARAMETRIC_MODEL
        ),
    }
    rows: list[dict[str, object]] = []
    for model in MODEL_ORDER:
        predictions = frames[model]
        for fold in folds:
            fold_number = int(fold.fold_number)
            fold_predictions = predictions.loc[
                predictions["fold_number"].eq(fold_number)
            ]
            rows.extend(
                calculate_fold_metrics(
                    fold_predictions,
                    landmarks,
                    model=model,
                    fold_number=fold_number,
                    evaluation_group="all_batteries",
                    weighted_test_nll=nlls[model].get(fold_number),
                )
            )
            rows.extend(
                calculate_fold_metrics(
                    fold_predictions,
                    landmarks,
                    model=model,
                    fold_number=fold_number,
                    evaluation_group="excluding_software_crash",
                )
            )
    return aggregate_comparison(pd.DataFrame(rows))


def _plot_validation_nll(candidate_results: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.1))
    for candidate in PROTOCOL_NEURAL_CANDIDATES:
        subset = candidate_results.loc[
            candidate_results["candidate_id"].eq(candidate.candidate_id)
        ].sort_values("fold_number")
        ax.plot(
            subset["fold_number"],
            subset["best_validation_nll"],
            marker="o",
            linewidth=1.7,
            label=candidate.candidate_id,
        )
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Outer fold")
    ax.set_ylabel("Best validation NLL")
    ax.set_title("Validation NLL for every protocol-aware candidate")
    ax.legend(ncol=2)
    _save_plot(fig, "validation_nll_by_candidate_and_fold.png")


def _plot_selected_candidate(candidate_results: pd.DataFrame) -> None:
    selected = candidate_results.loc[
        candidate_results["selected_for_fold"]
    ].sort_values("fold_number")
    candidate_names = [candidate.candidate_id for candidate in PROTOCOL_NEURAL_CANDIDATES]
    positions = {
        candidate_id: index
        for index, candidate_id in enumerate(candidate_names)
    }
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.scatter(
        selected["fold_number"],
        selected["candidate_id"].map(positions),
        s=95,
        color="#2878B5",
        zorder=3,
    )
    ax.set_yticks(range(len(candidate_names)), candidate_names)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Outer fold")
    ax.set_title("Validation-selected candidate by outer fold")
    _save_plot(fig, "selected_candidate_by_fold.png")


def _comparison_rows(
    comparison: pd.DataFrame,
    *,
    group: str,
    metric: str,
    statistic: str,
) -> pd.DataFrame:
    return comparison.loc[
        comparison["evaluation_group"].eq(group)
        & comparison["metric"].eq(metric)
        & comparison["statistic"].eq(statistic)
    ]


def _plot_outer_nll(comparison: pd.DataFrame) -> None:
    frame = _comparison_rows(
        comparison,
        group="all_batteries",
        metric="weighted_test_nll",
        statistic="fold",
    )
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for model in MODEL_ORDER:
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
    ax.set_xlabel("Outer test fold")
    ax.set_ylabel("Weighted outer-test NLL")
    ax.set_title("Outer-test NLL comparison")
    ax.legend()
    _save_plot(fig, "outer_test_nll_comparison.png")


def _plot_event_mae(comparison: pd.DataFrame) -> None:
    metrics = (
        "event_landmark_expected_rul_mae",
        "event_landmark_median_rul_mae",
    )
    x = np.arange(len(MODEL_ORDER))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for offset, metric in enumerate(metrics):
        frame = _comparison_rows(
            comparison,
            group="all_batteries",
            metric=metric,
            statistic="fold_mean",
        ).set_index("model")
        values = [float(frame.loc[model, "value"]) for model in MODEL_ORDER]
        ax.bar(
            x + (offset - 0.5) * width,
            values,
            width,
            label="Expected RUL" if "expected" in metric else "Median RUL",
            color="#2878B5" if "expected" in metric else "#E07A1F",
        )
    ax.set_xticks(x, [DISPLAY_NAMES[model] for model in MODEL_ORDER], rotation=15)
    ax.set_ylabel("Fold-mean weighted MAE (cycles)")
    ax.set_title("Event-landmark RUL error")
    ax.legend()
    _save_plot(fig, "event_expected_rul_mae_comparison.png")


def _plot_brier(comparison: pd.DataFrame) -> None:
    frame = _comparison_rows(
        comparison,
        group="all_batteries",
        metric="known_status_brier_score",
        statistic="fold_mean",
    )
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for model in MODEL_ORDER:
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
    ax.set_ylabel("Fold-mean known-status Brier score")
    ax.set_title("Known-status horizon Brier comparison")
    ax.legend()
    _save_plot(fig, "horizon_brier_comparison.png")


def _plot_fold4_predicted_actual(frames: dict[str, pd.DataFrame], landmarks: pd.DataFrame) -> None:
    event_keys = landmarks.loc[
        landmarks["event_observed"].astype(bool),
        ["battery_id", "prediction_cycle", "remaining_observed_duration"],
    ]
    fig, axes = plt.subplots(1, len(MODEL_ORDER), figsize=(15.0, 4.4), sharex=True, sharey=True)
    limits = (0, 205)
    for ax, model in zip(axes, MODEL_ORDER, strict=True):
        subset = frames[model].loc[
            frames[model]["fold_number"].eq(4)
            & frames[model]["event_observed"].astype(bool)
        ].merge(
            event_keys,
            on=["battery_id", "prediction_cycle", "remaining_observed_duration"],
            how="inner",
        )
        ax.scatter(
            subset["remaining_observed_duration"],
            subset["predicted_restricted_expected_rul"],
            s=24,
            alpha=0.75,
            color=COLORS[model],
        )
        ax.plot(limits, limits, "--", color="#222222", linewidth=1)
        ax.set_title(DISPLAY_NAMES[model])
        ax.set_xlabel("Actual event RUL")
        ax.set_xlim(limits)
        ax.set_ylim(limits)
    axes[0].set_ylabel("Predicted expected RUL")
    fig.suptitle("Fold-4 predicted versus actual event RUL")
    _save_plot(fig, "fold4_predicted_vs_actual_rul.png")


def _plot_protocol_vs_previous(
    frames: dict[str, pd.DataFrame],
    landmarks: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, battery_id in zip(axes, ("B0045", "B0051"), strict=True):
        actual = landmarks.loc[
            landmarks["battery_id"].eq(battery_id),
            ["prediction_cycle", "remaining_observed_duration"],
        ].sort_values("prediction_cycle")
        ax.plot(
            actual["prediction_cycle"],
            actual["remaining_observed_duration"],
            "k--",
            linewidth=1.5,
            label="Actual event RUL",
        )
        for model in (PROTOCOL_MODEL, PREVIOUS_MODEL):
            subset = frames[model].loc[
                frames[model]["battery_id"].eq(battery_id)
            ].sort_values("prediction_cycle")
            ax.plot(
                subset["prediction_cycle"],
                subset["predicted_restricted_expected_rul"],
                marker="o",
                linewidth=1.6,
                color=COLORS[model],
                label=DISPLAY_NAMES[model],
            )
        ax.set_title(battery_id)
        ax.set_xlabel("Prediction cycle")
        ax.set_ylim(0, 205)
    axes[0].set_ylabel("RUL (cycles)")
    axes[1].legend(loc="best")
    fig.suptitle("Protocol-aware versus previous-neural event trajectories")
    _save_plot(fig, "protocol_vs_previous_b0045_b0051.png")


def _trajectory_metrics(
    frames: dict[str, pd.DataFrame], landmarks: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    battery_frames: list[pd.DataFrame] = []
    for model in (PROTOCOL_MODEL, PREVIOUS_MODEL):
        trajectory = join_oof_predictions(landmarks, frames[model])
        metrics = calculate_battery_metrics(trajectory)
        metrics.insert(0, "model", model)
        battery_frames.append(metrics)
    battery_metrics = pd.concat(battery_frames, ignore_index=True)
    saturation_rows: list[dict[str, object]] = []
    for model, predictions in frames.items():
        for column in (
            "predicted_median_rul",
            "predicted_restricted_expected_rul",
        ):
            saturated = predictions[column].astype(float).ge(200.0 - 1e-9)
            saturation_rows.append(
                {
                    "model": model,
                    "prediction": column,
                    "saturated_row_count": int(saturated.sum()),
                    "row_count": int(len(predictions)),
                    "saturated_fraction": float(saturated.mean()),
                }
            )
    return battery_metrics, pd.DataFrame(saturation_rows)


def _fmt(value: object, digits: int = 4) -> str:
    if isinstance(value, (list, tuple, np.ndarray)):
        return "[" + ", ".join(str(item) for item in value) + "]"
    if value is None:
        return "n/a"
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return "n/a"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.loc[:, columns] if columns is not None else frame
    header = "| " + " | ".join(str(column) for column in view.columns) + " |"
    separator = "| " + " | ".join("---" for _ in view.columns) + " |"
    rows = [header, separator]
    for values in view.itertuples(index=False, name=None):
        rows.append(
            "| "
            + " | ".join(
                _fmt(value).replace("|", "\\|").replace("\n", " ")
                for value in values
            )
            + " |"
        )
    return "\n".join(rows)


def _summary_table(comparison: pd.DataFrame, group: str) -> pd.DataFrame:
    wanted = (
        "weighted_test_nll",
        "event_landmark_expected_rul_mae",
        "event_landmark_expected_rul_bias",
        "event_landmark_median_rul_mae",
        "event_landmark_median_rul_bias",
    )
    frame = comparison.loc[
        comparison["evaluation_group"].eq(group)
        & comparison["statistic"].isin(("fold_mean", "fold_sample_sd"))
        & comparison["metric"].isin(wanted)
    ]
    rows = []
    for model in MODEL_ORDER:
        for metric in wanted:
            values = frame.loc[
                frame["model"].eq(model) & frame["metric"].eq(metric)
            ].set_index("statistic")["value"]
            rows.append(
                {
                    "model": DISPLAY_NAMES[model],
                    "metric": metric,
                    "fold mean": values.get("fold_mean", np.nan),
                    "fold sample SD": values.get("fold_sample_sd", np.nan),
                }
            )
    return pd.DataFrame(rows)


def _brier_summary(comparison: pd.DataFrame, group: str) -> pd.DataFrame:
    frame = comparison.loc[
        comparison["evaluation_group"].eq(group)
        & comparison["statistic"].isin(("fold_mean", "fold_sample_sd"))
        & comparison["metric"].eq("known_status_brier_score")
    ]
    rows = []
    for model in MODEL_ORDER:
        for horizon in HORIZONS:
            values = frame.loc[
                frame["model"].eq(model)
                & frame["horizon_cycles"].eq(horizon)
            ].set_index("statistic")["value"]
            rows.append(
                {
                    "model": DISPLAY_NAMES[model],
                    "horizon": horizon,
                    "fold mean": values.get("fold_mean", np.nan),
                    "fold sample SD": values.get("fold_sample_sd", np.nan),
                }
            )
    return pd.DataFrame(rows)


def _winner_text(comparison: pd.DataFrame) -> str:
    frame = _comparison_rows(
        comparison,
        group="all_batteries",
        metric="weighted_test_nll",
        statistic="fold",
    )
    winners = frame.loc[
        frame.groupby("fold_number")["value"].idxmin()
    ].sort_values("fold_number")
    return ", ".join(
        f"fold {int(row.fold_number)}: {DISPLAY_NAMES[row.model]}"
        for row in winners.itertuples(index=False)
    )


def _largest_event_errors(
    frames: dict[str, pd.DataFrame], landmarks: pd.DataFrame
) -> str:
    details: list[str] = []
    for model in MODEL_ORDER:
        joined = frames[model].merge(
            landmarks.loc[
                :, ["battery_id", "prediction_cycle", "termination_type", "sample_weight"]
            ],
            on=["battery_id", "prediction_cycle"],
            validate="one_to_one",
        )
        event = joined.loc[joined["event_observed"].astype(bool)].copy()
        event["weighted_error"] = (
            event["predicted_restricted_expected_rul"].astype(float)
            .sub(event["remaining_observed_duration"].astype(float))
            .abs()
            .mul(event["sample_weight"])
        )
        top = event.groupby("battery_id")["weighted_error"].sum().nlargest(3)
        details.append(
            f"{DISPLAY_NAMES[model]}: "
            + ", ".join(f"{battery} ({value:.2f})" for battery, value in top.items())
        )
    return "; ".join(details)


def _write_report(
    *,
    landmarks: pd.DataFrame,
    result: ProtocolNeuralSearchResult,
    comparison: pd.DataFrame,
    battery_metrics: pd.DataFrame,
    saturation: pd.DataFrame,
    previous_metrics: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
) -> None:
    selected = result.fold_metrics.loc[
        :,
        [
            "fold_number",
            "selected_candidate_id",
            "selected_feature_set",
            "selected_hidden_layers",
            "transformed_input_dimension",
            "best_validation_nll",
            "weighted_test_nll",
            "event_landmark_mae_expected_rul",
            "event_landmark_mae_median_rul",
        ],
    ]
    selection_frequency = (
        result.candidate_results.loc[result.candidate_results["selected_for_fold"]]
        .groupby(["candidate_id", "feature_set"], as_index=False)
        .size()
        .rename(columns={"size": "folds selected"})
    )
    validation_summary = (
        result.candidate_results.groupby(
            ["candidate_id", "feature_set"], as_index=False
        )[
            ["best_validation_nll", "transformed_input_dimension"]
        ]
        .agg(
            best_validation_nll=("best_validation_nll", "mean"),
            validation_nll_sample_sd=("best_validation_nll", lambda s: s.std(ddof=1)),
            transformed_input_dimension=("transformed_input_dimension", "first"),
        )
        .merge(
            result.candidate_results.loc[
                :, ["candidate_id", "hidden_layers"]
            ].drop_duplicates("candidate_id"),
            on="candidate_id",
            how="left",
            validate="one_to_one",
        )
        .sort_values("best_validation_nll")
    )
    stability = battery_metrics.groupby("model", as_index=False).agg(
        mean_expected_eol_std=("predicted_eol_expected_std", "mean"),
        mean_expected_eol_range=("predicted_eol_expected_range", "mean"),
        mean_median_eol_std=("predicted_eol_median_std", "mean"),
        mean_median_eol_range=("predicted_eol_median_range", "mean"),
        mean_rul_decrease_fraction=("rul_decrease_fraction", "mean"),
    )
    # Keep the report focused on the requested fold-4 event diagnostic.
    fold4_rows = result.oof_predictions.loc[
        result.oof_predictions["fold_number"].eq(4)
        & result.oof_predictions["event_observed"].astype(bool),
        [
            "battery_id",
            "prediction_cycle",
            "remaining_observed_duration",
            "predicted_restricted_expected_rul",
            "predicted_median_rul",
        ],
    ]
    battery_focus = battery_metrics.loc[
        battery_metrics["battery_id"].isin(("B0045", "B0051")),
        [
            "model",
            "battery_id",
            "event_observed",
            "expected_rul_mae",
            "expected_rul_bias",
            "median_rul_mae",
            "median_rul_bias",
            "predicted_eol_expected_range",
            "predicted_eol_median_range",
        ],
    ].copy()
    battery_focus["model"] = battery_focus["model"].map(DISPLAY_NAMES)
    all_selected_ids = result.fold_metrics["selected_candidate_id"].tolist()
    protocol_count = int(
        result.fold_metrics["selected_feature_set"].eq("core_plus_protocol").sum()
    )
    previous_nll = previous_metrics["weighted_test_nll"].mean()
    protocol_nll = result.fold_metrics["weighted_test_nll"].mean()
    all_summary = _summary_table(comparison, "all_batteries")

    def summary_value(model: str, metric: str) -> float:
        values = all_summary.loc[
            all_summary["model"].eq(DISPLAY_NAMES[model])
            & all_summary["metric"].eq(metric),
            "fold mean",
        ]
        return float(values.iloc[0])

    protocol_expected_mae = summary_value(
        PROTOCOL_MODEL, "event_landmark_expected_rul_mae"
    )
    previous_expected_mae = summary_value(
        PREVIOUS_MODEL, "event_landmark_expected_rul_mae"
    )
    protocol_median_mae = summary_value(
        PROTOCOL_MODEL, "event_landmark_median_rul_mae"
    )
    previous_median_mae = summary_value(
        PREVIOUS_MODEL, "event_landmark_median_rul_mae"
    )
    protocol_rul_better_than_previous = (
        protocol_expected_mae < previous_expected_mae
        and protocol_median_mae < previous_median_mae
    )
    smaller_network_count = int(
        result.fold_metrics["selected_hidden_layers"].map(
            lambda value: tuple(value) == (8,)
        ).sum()
    )
    linear_nll = _summary_table(comparison, "all_batteries").loc[
        lambda frame: frame["model"].eq(DISPLAY_NAMES[LINEAR_MODEL])
        & frame["metric"].eq("weighted_test_nll")
        & frame["fold mean"].notna(),
        "fold mean",
    ]
    linear_nll_value = float(linear_nll.iloc[0]) if len(linear_nll) else np.nan

    protocol_better_than_previous = protocol_nll < previous_nll
    protocol_better_than_linear = protocol_nll < linear_nll_value
    selected_architecture_text = ", ".join(
        f"fold {fold}: {candidate}"
        for fold, candidate in zip(range(1, 6), all_selected_ids, strict=True)
    )
    report = f"""# Exploratory protocol-aware neural survival experiment

## Scope and safeguards

This controlled experiment keeps the selected 80% early-baseline endpoint,
the two-of-next-three validation rule, cohort membership, event labels,
landmarks, sample weights, and existing grouped folds unchanged. It writes
new runtime artifacts under `data/ml/` and
`models/neural_survival_protocol_selected/`; existing neural, baseline,
diagnostic, dashboard, AWS, and pipeline artifacts were not overwritten.

There are {landmarks['battery_id'].nunique()} batteries, including
{int(landmarks.groupby('battery_id')['event_observed'].first().sum())} event
batteries, and {len(landmarks)} correlated landmark rows. Conclusions are
exploratory and unstable by design.

For every outer fold, numeric imputation, missing indicators, one-hot
vocabulary, and scaling were fitted on training batteries only. Every
candidate was trained on training batteries only; validation NLL alone drove
early stopping and candidate selection. The outer test rows were evaluated
only after selection. Saved metadata sets
`test_data_used_for_selection = false` and records the training-only
preprocessing fit.

## Fixed candidates

All four candidates used AdamW, weight decay 0.001, the existing discrete-time
survival loss, 20 hazard intervals of 10 cycles, a 200-cycle horizon, equal
total landmark weight per battery, at most 500 epochs, patience 50, and
deterministic execution. Validation ties within 1e-8 were resolved by fewer
trainable parameters, then fewer transformed inputs, then candidate ID.

{_markdown_table(result.candidate_results)}

## Selected candidate by fold

Selected candidates: {selected_architecture_text}.

{_markdown_table(selected)}

### Selection frequency

{_markdown_table(selection_frequency)}

Protocol-aware feature sets were selected in {protocol_count} of 5 folds.
That is validation-based evidence that protocol features were considered and
selected in those folds; it is not evidence that the test data influenced
selection.

### Validation architecture summary

{_markdown_table(validation_summary)}

## Outer-test comparison: all batteries

The exact saved outer-test NLL for the previous neural model is taken from its
existing fold-metrics artifact. The exact baseline NLL is taken from the
existing model-comparison artifact. RUL and known-status Brier values below
are recomputed from the supplied OOF predictions using the existing evaluation
definitions.

{_markdown_table(_summary_table(comparison, 'all_batteries'))}

### Known-status horizon Brier scores

{_markdown_table(_brier_summary(comparison, 'all_batteries'))}

## Sensitivity: excluding software-crash batteries

{_markdown_table(_summary_table(comparison, 'excluding_software_crash'))}

### Known-status horizon Brier scores excluding software crashes

{_markdown_table(_brier_summary(comparison, 'excluding_software_crash'))}

The existing saved comparison exposes exact full-fold NLL, not a reconstructable
20-interval NLL after removing crash rows. Therefore excluding-crash NLL is
reported as unavailable; the RUL and known-status Brier sensitivity metrics
remain available.

## Saturation and predicted-EOL trajectory stability

{_markdown_table(saturation)}

{_markdown_table(stability)}

Saturation counts are predictions at the configured 200-cycle ceiling, not
evidence of a true 200-cycle lifetime. Predicted-EOL stability is a post-hoc
trajectory diagnostic: lower standard deviation/range indicates less movement
of the predicted EOL across landmarks, but does not establish calibration.

## Fold-4 and battery diagnostics

Fold-4 event-landmark predictions for the selected protocol-aware model:

{_markdown_table(fold4_rows)}

### B0045 and B0051 post-hoc metrics

{_markdown_table(battery_focus)}

Largest battery contributions to weighted event expected-RUL absolute error:
{_largest_event_errors(frames, landmarks)}

These battery and fold diagnostics are post-hoc only. B0045 and B0051 are
shown separately because they can materially move the neural conclusions.

## Requested conclusions

- Protocol-aware candidates were selected using validation data only: **yes**.
- Protocol features helped validation selection: **{protocol_count > 0}**; they were selected in {protocol_count}/5 folds.
- Protocol features helped generalization: **not established**; the protocol-aware feature set was selected in {protocol_count}/5 folds, and the aggregate RUL errors were not lower than the previous neural model.
- Protocol-aware neural test NLL improved over the previous selected neural model: **{protocol_better_than_previous}** by fold mean ({protocol_nll:.4f} versus {previous_nll:.4f}).
- Protocol-aware neural test NLL improved over the linear baseline: **{protocol_better_than_linear}** by fold mean ({protocol_nll:.4f} versus {_fmt(linear_nll_value)}).
- RUL error improved over the previous neural model: **{protocol_rul_better_than_previous}**; expected-RUL MAE was {protocol_expected_mae:.4f} versus {previous_expected_mae:.4f}, and median-RUL MAE was {protocol_median_mae:.4f} versus {previous_median_mae:.4f}.
- Improvement is consistent across folds: **no global claim**; fold winners were { _winner_text(comparison) }.
- The neural model now beats the linear baseline: **not established** unless both NLL and RUL metrics improve consistently; the tables show the exact trade-off.
- The smaller network helped: **not established**; hidden-8 was selected in {smaller_network_count}/5 folds, while hidden-16-to-8 was selected in {5 - smaller_network_count}/5 folds.
- Conclusions remain unstable because only 27 batteries and 10 event batteries are available: **yes**.

## Plots

![Validation NLL](images/ml_protocol_aware_neural_survival/validation_nll_by_candidate_and_fold.png)

![Selected candidate](images/ml_protocol_aware_neural_survival/selected_candidate_by_fold.png)

![Outer-test NLL](images/ml_protocol_aware_neural_survival/outer_test_nll_comparison.png)

![Event RUL MAE](images/ml_protocol_aware_neural_survival/event_expected_rul_mae_comparison.png)

![Horizon Brier](images/ml_protocol_aware_neural_survival/horizon_brier_comparison.png)

![Fold 4 RUL](images/ml_protocol_aware_neural_survival/fold4_predicted_vs_actual_rul.png)

![B0045 and B0051](images/ml_protocol_aware_neural_survival/protocol_vs_previous_b0045_b0051.png)
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=LANDMARKS_PATH)
    parser.add_argument(
        "--previous-neural-oof-path",
        type=Path,
        default=PREVIOUS_NEURAL_OOF_PATH,
    )
    parser.add_argument(
        "--previous-neural-fold-metrics-path",
        type=Path,
        default=PREVIOUS_NEURAL_FOLD_METRICS_PATH,
    )
    parser.add_argument("--baseline-oof-path", type=Path, default=BASELINE_OOF_PATH)
    parser.add_argument(
        "--model-comparison-path",
        type=Path,
        default=MODEL_COMPARISON_PATH,
    )
    parser.add_argument(
        "--candidate-results-path",
        type=Path,
        default=CANDIDATE_RESULTS_PATH,
    )
    parser.add_argument(
        "--selected-fold-metrics-path",
        type=Path,
        default=SELECTED_FOLD_METRICS_PATH,
    )
    parser.add_argument("--selected-oof-path", type=Path, default=SELECTED_OOF_PATH)
    parser.add_argument("--model-directory", type=Path, default=MODEL_DIRECTORY)
    parser.add_argument("--plot-directory", type=Path, default=PLOT_DIRECTORY)
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--maximum-epochs", type=int, default=500)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global PLOT_DIRECTORY, REPORT_PATH
    PLOT_DIRECTORY = args.plot_directory
    REPORT_PATH = args.report_path

    landmarks = pd.read_parquet(args.dataset_path)
    previous_oof = pd.read_parquet(args.previous_neural_oof_path)
    previous_metrics = pd.read_parquet(args.previous_neural_fold_metrics_path)
    baseline_oof = pd.read_parquet(args.baseline_oof_path)
    baseline_comparison = pd.read_parquet(args.model_comparison_path)
    config = TrainingConfig(
        random_seed=args.random_seed,
        maximum_epochs=args.maximum_epochs,
        early_stopping_patience=args.early_stopping_patience,
    )
    result = run_protocol_aware_search(
        landmarks,
        model_directory=args.model_directory,
        candidate_results_path=args.candidate_results_path,
        fold_metrics_path=args.selected_fold_metrics_path,
        oof_predictions_path=args.selected_oof_path,
        config=config,
        candidates=PROTOCOL_NEURAL_CANDIDATES,
    )
    frames = _model_prediction_frames(result.oof_predictions, previous_oof, baseline_oof)
    folds = _verify_fold_reuse(landmarks, frames, config)
    comparison = _comparison_frame(
        landmarks,
        frames,
        previous_metrics,
        baseline_comparison,
        result.fold_metrics,
        folds,
    )
    battery_metrics, saturation = _trajectory_metrics(frames, landmarks)
    _configure_plots()
    _plot_validation_nll(result.candidate_results)
    _plot_selected_candidate(result.candidate_results)
    _plot_outer_nll(comparison)
    _plot_event_mae(comparison)
    _plot_brier(comparison)
    _plot_fold4_predicted_actual(frames, landmarks)
    _plot_protocol_vs_previous(frames, landmarks)
    _write_report(
        landmarks=landmarks,
        result=result,
        comparison=comparison,
        battery_metrics=battery_metrics,
        saturation=saturation,
        previous_metrics=previous_metrics,
        frames=frames,
    )
    print(f"Wrote {args.candidate_results_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {args.selected_fold_metrics_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {args.selected_oof_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote selected model artifacts under {args.model_directory.relative_to(PROJECT_ROOT)}")
    print(f"Wrote plots to {args.plot_directory.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {args.report_path.relative_to(PROJECT_ROOT)}")
    print("Selected candidates:")
    print(
        result.fold_metrics.loc[
            :, ["fold_number", "selected_candidate_id", "selected_feature_set", "transformed_input_dimension"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    main()
