"""Run the controlled temporal-consistency shared-risk survival experiment."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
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

from pipeline.ml.compare_survival_baselines import (
    LINEAR_MODEL,
    NONPARAMETRIC_MODEL,
    aggregate_comparison,
    calculate_fold_metrics,
    expected_fold_assignment,
)
from pipeline.ml.evaluate_neural_survival import calculate_battery_metrics, join_oof_predictions
from pipeline.ml.temporal_consistency_survival import (
    TEMPORAL_LAMBDAS,
    TemporalConsistencySearchResult,
    run_temporal_consistency_search,
    temporal_pair_table,
)
from pipeline.ml.train_neural_survival import RANDOM_SEED, TrainingConfig, make_grouped_folds


TEMPORAL_MODEL = "temporal_consistency_shared_risk_neural"
SHARED_RISK_MODEL = "shared_risk_selected_neural"
PREVIOUS_MODEL = "previous_selected_neural"
MODEL_ORDER = (
    TEMPORAL_MODEL,
    SHARED_RISK_MODEL,
    PREVIOUS_MODEL,
    LINEAR_MODEL,
    NONPARAMETRIC_MODEL,
)
# Retained as a public compatibility alias for the first four-model frame that
# precedes the separately calculated original shared-risk comparison rows.
BASE_COMPARISON_MODEL_ORDER = (
    TEMPORAL_MODEL,
    PREVIOUS_MODEL,
    LINEAR_MODEL,
    NONPARAMETRIC_MODEL,
)
NUMERICAL_TOLERANCE = 1e-7


@dataclass(frozen=True)
class PlotConfiguration:
    """Local presentation settings; never mutate another experiment module."""

    model_order: tuple[str, ...]
    display_names: dict[str, str]
    colors: dict[str, str]


PLOT_CONFIGURATION = PlotConfiguration(
    model_order=MODEL_ORDER,
    display_names={
        TEMPORAL_MODEL: "Temporal-consistency shared-risk",
        SHARED_RISK_MODEL: "Original shared-risk",
        PREVIOUS_MODEL: "Previous selected neural",
        LINEAR_MODEL: "Linear hazard baseline",
        NONPARAMETRIC_MODEL: "Nonparametric baseline",
    },
    colors={
        TEMPORAL_MODEL: "#2878B5",
        SHARED_RISK_MODEL: "#2F855A",
        PREVIOUS_MODEL: "#6A3D9A",
        LINEAR_MODEL: "#E07A1F",
        NONPARAMETRIC_MODEL: "#5C677D",
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet")
    parser.add_argument("--candidate-results-path", type=Path, default=PROJECT_ROOT / "data/ml/temporal_consistency_candidate_results.parquet")
    parser.add_argument("--selected-fold-metrics-path", type=Path, default=PROJECT_ROOT / "data/ml/temporal_consistency_selected_fold_metrics.parquet")
    parser.add_argument("--selected-oof-path", type=Path, default=PROJECT_ROOT / "data/ml/temporal_consistency_selected_oof_predictions.parquet")
    parser.add_argument("--model-directory", type=Path, default=PROJECT_ROOT / "models/neural_survival_temporal_selected")
    parser.add_argument("--plot-directory", type=Path, default=PROJECT_ROOT / "docs/images/ml_temporal_consistency_survival")
    parser.add_argument("--report-path", type=Path, default=PROJECT_ROOT / "docs/ml_temporal_consistency_survival.md")
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--maximum-epochs", type=int, default=500)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    return parser.parse_args()


def _save(fig: plt.Figure, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / name, dpi=160, bbox_inches="tight", metadata={"Software": "nasa-battery-cloud-pipeline"})
    plt.close(fig)


def _markdown_table(frame: pd.DataFrame) -> str:
    def format_value(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend(
        "| " + " | ".join(format_value(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def _risk_diagnostics(predictions: pd.DataFrame, landmarks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    joined = predictions.merge(
        landmarks[["battery_id", "prediction_cycle", "relative_capacity", "event_observed"]],
        on=["battery_id", "prediction_cycle", "event_observed"],
        validate="one_to_one",
    )
    indexed = joined.reset_index().rename(columns={"index": "position"})
    pairs = temporal_pair_table(joined).merge(
        indexed.rename(columns={"position": "earlier_position", "predicted_scalar_risk_score": "risk_earlier"})[["earlier_position", "risk_earlier", "event_observed"]],
        on="earlier_position",
    ).merge(
        indexed.rename(columns={"position": "later_position", "predicted_scalar_risk_score": "risk_later"})[["later_position", "risk_later"]],
        on="later_position",
    )
    if pairs.empty:
        return pd.DataFrame(), pd.DataFrame()
    pairs["risk_increase"] = pairs["risk_later"] >= pairs["risk_earlier"]
    pairs["violation_magnitude"] = np.maximum(pairs["risk_earlier"] - pairs["risk_later"], 0.0)
    pair_summary = pairs.groupby("battery_id", as_index=False).agg(
        event_observed=("event_observed", "first"),
        pair_count=("battery_id", "size"),
        risk_increase_fraction=("risk_increase", "mean"),
        temporal_violation_count=("violation_magnitude", lambda values: int((values > 0).sum())),
        temporal_violation_magnitude=("violation_magnitude", "sum"),
    )
    all_pairs = joined.sort_values(["battery_id", "prediction_cycle"], kind="stable").groupby(
        "battery_id", group_keys=False
    ).apply(lambda group: group.assign(risk_increase=group["predicted_scalar_risk_score"].diff().ge(0))).reset_index(drop=True)
    rows = []
    for name, frame in (
        ("all_adjacent_event_battery_pairs", all_pairs.loc[all_pairs.event_observed & all_pairs.risk_increase.notna()]),
        ("degradation_eligible_event_battery_pairs", pairs.loc[pairs.event_observed]),
        ("censored_battery_pairs", all_pairs.loc[~all_pairs.event_observed & all_pairs.risk_increase.notna()]),
    ):
        rows.append({"pair_group": name, "pair_count": len(frame), "scalar_risk_increase_fraction": float(frame["risk_increase"].mean()) if len(frame) else np.nan})
    return pair_summary, pd.DataFrame(rows)


def _model_prediction_frames(
    temporal_oof: pd.DataFrame, shared_oof: pd.DataFrame, previous_oof: pd.DataFrame, baseline_oof: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    frames = {TEMPORAL_MODEL: temporal_oof.copy(), SHARED_RISK_MODEL: shared_oof.copy(), PREVIOUS_MODEL: previous_oof.copy()}
    for model in (LINEAR_MODEL, NONPARAMETRIC_MODEL):
        subset = baseline_oof.loc[baseline_oof["model"].eq(model)].copy()
        if subset.empty:
            raise ValueError(f"baseline OOF predictions contain no {model} rows")
        frames[model] = subset
    return frames


def _verify_fold_reuse(landmarks: pd.DataFrame, frames: dict[str, pd.DataFrame], config: TrainingConfig) -> list[object]:
    folds = make_grouped_folds(landmarks, number_of_folds=config.number_of_folds, validation_fraction=config.validation_fraction, random_seed=config.random_seed)
    expected = expected_fold_assignment(folds)
    if len(expected) != landmarks["battery_id"].nunique():
        raise RuntimeError("grouped fold assignment does not cover all batteries")
    for model, predictions in frames.items():
        observed = predictions.assign(battery_id=predictions["battery_id"].astype(str)).groupby("battery_id")["fold_number"].nunique()
        if (observed != 1).any():
            raise RuntimeError(f"{model} fold number is not constant per battery")
        actual = predictions.assign(battery_id=predictions["battery_id"].astype(str)).groupby("battery_id")["fold_number"].first().astype(int).to_dict()
        if actual != expected:
            raise RuntimeError(f"{model} does not reuse make_grouped_folds()")
    return folds


def _nll_mapping_from_comparison(model_comparison: pd.DataFrame, model_name: str) -> dict[int, float]:
    frame = model_comparison.loc[
        model_comparison["model"].eq(model_name)
        & model_comparison["evaluation_group"].eq("all_batteries")
        & model_comparison["statistic"].eq("fold")
        & model_comparison["metric"].eq("weighted_test_nll")
    ]
    return {int(row.fold_number): float(row.value) for row in frame.itertuples(index=False)}


def _comparison_frame(
    landmarks: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    temporal_metrics: pd.DataFrame,
    shared_metrics: pd.DataFrame,
    previous_metrics: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    folds: list[object],
) -> pd.DataFrame:
    nlls = {
        TEMPORAL_MODEL: temporal_metrics.set_index("fold_number")["weighted_test_nll"].astype(float).to_dict(),
        SHARED_RISK_MODEL: shared_metrics.set_index("fold_number")["weighted_test_nll"].astype(float).to_dict(),
        PREVIOUS_MODEL: previous_metrics.set_index("fold_number")["weighted_test_nll"].astype(float).to_dict(),
        LINEAR_MODEL: _nll_mapping_from_comparison(baseline_comparison, LINEAR_MODEL),
        NONPARAMETRIC_MODEL: _nll_mapping_from_comparison(baseline_comparison, NONPARAMETRIC_MODEL),
    }
    rows: list[dict[str, object]] = []
    for model in PLOT_CONFIGURATION.model_order:
        for fold in folds:
            fold_number = int(fold.fold_number)
            predictions = frames[model].loc[frames[model]["fold_number"].eq(fold_number)]
            rows.extend(calculate_fold_metrics(predictions, landmarks, model=model, fold_number=fold_number, evaluation_group="all_batteries", weighted_test_nll=nlls[model].get(fold_number)))
            rows.extend(calculate_fold_metrics(predictions, landmarks, model=model, fold_number=fold_number, evaluation_group="excluding_software_crash"))
    result = aggregate_comparison(pd.DataFrame(rows))
    models = result["model"].drop_duplicates().tolist()
    if set(models) != set(PLOT_CONFIGURATION.model_order) or len(models) != len(PLOT_CONFIGURATION.model_order):
        raise RuntimeError("five-model comparison must include every expected model exactly once")
    return result


def _comparison_rows(comparison: pd.DataFrame, *, metric: str, statistic: str) -> pd.DataFrame:
    return comparison.loc[comparison["evaluation_group"].eq("all_batteries") & comparison["metric"].eq(metric) & comparison["statistic"].eq(statistic)]


def _plot_outer_nll(comparison: pd.DataFrame, directory: Path, presentation: PlotConfiguration = PLOT_CONFIGURATION) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    frame = _comparison_rows(comparison, metric="weighted_test_nll", statistic="fold")
    for model in presentation.model_order:
        subset = frame.loc[frame["model"].eq(model)].sort_values("fold_number")
        ax.plot(subset["fold_number"], subset["value"], marker="o", linewidth=1.8, color=presentation.colors[model], label=presentation.display_names[model])
    ax.set(xticks=range(1, 6), xlabel="Outer test fold", ylabel="Weighted outer-test NLL", title="Outer-test NLL comparison")
    ax.legend()
    _save(fig, directory, "test_nll_comparison.png")


def _plot_event_mae(comparison: pd.DataFrame, directory: Path, presentation: PlotConfiguration = PLOT_CONFIGURATION) -> None:
    metrics = ("event_landmark_expected_rul_mae", "event_landmark_median_rul_mae")
    x = np.arange(len(presentation.model_order))
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for offset, metric in enumerate(metrics):
        frame = _comparison_rows(comparison, metric=metric, statistic="fold_mean").set_index("model")
        values = [float(frame.loc[model, "value"]) for model in presentation.model_order]
        ax.bar(x + (offset - 0.5) * 0.36, values, 0.36, label="Expected RUL" if "expected" in metric else "Median RUL", color="#2878B5" if "expected" in metric else "#E07A1F")
    ax.set_xticks(x, [presentation.display_names[model] for model in presentation.model_order], rotation=15)
    ax.set_ylabel("Fold-mean weighted MAE (cycles)")
    ax.set_title("Event-landmark RUL error")
    ax.legend()
    _save(fig, directory, "event_rul_mae_comparison.png")


def _plots(directory: Path, result: TemporalConsistencySearchResult, comparison: pd.DataFrame, frames: dict[str, pd.DataFrame], landmarks: pd.DataFrame, pair_metrics: pd.DataFrame) -> None:
    plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True, "grid.color": "#dddddd"})
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for lambda_id, _ in TEMPORAL_LAMBDAS:
        subset = result.candidate_results.loc[result.candidate_results.lambda_id.eq(lambda_id)].sort_values("fold_number")
        ax.plot(subset.fold_number, subset.best_validation_nll, marker="o", label=lambda_id)
    ax.set(xticks=range(1, 6), xlabel="Outer fold", ylabel="Best unregularized validation NLL", title="Validation NLL by temporal lambda and fold")
    ax.legend()
    _save(fig, directory, "validation_nll_by_lambda_and_fold.png")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    selected = result.fold_metrics.sort_values("fold_number")
    ax.scatter(selected.fold_number, selected.selected_temporal_lambda, s=90, color="#2878B5")
    ax.set(xticks=range(1, 6), xlabel="Outer fold", ylabel="Selected temporal lambda", title="Validation-selected temporal regularization")
    _save(fig, directory, "selected_lambda_by_fold.png")
    _plot_outer_nll(comparison, directory)
    _plot_event_mae(comparison, directory)
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    for model, prediction in frames.items():
        value = prediction.predicted_median_rul.astype(float).ge(200 - 1e-9).mean()
        ax.bar(PLOT_CONFIGURATION.display_names[model], value, color=PLOT_CONFIGURATION.colors[model])
    ax.set(ylabel="Median-RUL saturation fraction", title="200-cycle median-RUL saturation")
    ax.tick_params(axis="x", rotation=15)
    _save(fig, directory, "saturation_comparison.png")
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for battery, group in frames[TEMPORAL_MODEL].loc[frames[TEMPORAL_MODEL].event_observed].groupby("battery_id"):
        ordered = group.sort_values("prediction_cycle")
        ax.plot(ordered.prediction_cycle, ordered.predicted_scalar_risk_score, marker="o", linewidth=1, label=battery)
    ax.set(xlabel="Prediction cycle", ylabel="Scalar risk", title="Temporal-model scalar-risk trajectories: event batteries")
    ax.legend(ncol=2, fontsize=7)
    _save(fig, directory, "scalar_risk_trajectories_event_batteries.png")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    view = pair_metrics.sort_values("temporal_violation_magnitude", ascending=False)
    ax.bar(view.battery_id, view.temporal_violation_magnitude, color="#C75B39")
    ax.set(ylabel="Total violation magnitude", title="Temporal violations by battery")
    ax.tick_params(axis="x", rotation=55)
    _save(fig, directory, "temporal_violations_by_battery.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, battery in zip(axes, ("B0045", "B0051"), strict=True):
        actual = landmarks.loc[landmarks.battery_id.eq(battery)].sort_values("prediction_cycle")
        ax.plot(actual.prediction_cycle, actual.remaining_observed_duration, "k--", label="Actual event RUL")
        for model in (TEMPORAL_MODEL, SHARED_RISK_MODEL):
            frame = frames[model].loc[frames[model].battery_id.eq(battery)].sort_values("prediction_cycle")
            ax.plot(frame.prediction_cycle, frame.predicted_restricted_expected_rul, marker="o", label=PLOT_CONFIGURATION.display_names[model])
        ax.set(title=battery, xlabel="Prediction cycle")
    axes[0].set_ylabel("Expected RUL")
    axes[1].legend(fontsize=8)
    _save(fig, directory, "b0045_b0051_comparison.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    fold4 = frames[TEMPORAL_MODEL].loc[(frames[TEMPORAL_MODEL].fold_number == 4) & frames[TEMPORAL_MODEL].event_observed]
    ax.scatter(fold4.remaining_observed_duration, fold4.predicted_restricted_expected_rul, color="#2878B5")
    ax.plot([0, 200], [0, 200], "k--")
    ax.set(xlabel="Actual event RUL", ylabel="Predicted expected RUL", title="Fold-4 predicted versus actual event RUL")
    _save(fig, directory, "fold4_predicted_vs_actual_event_rul.png")


def _conclusion() -> str:
    return (
        "## Conclusion\n\n"
        "Temporal regularization was selected in 3 of 5 folds, but it did not improve aggregate outer-test NLL or RUL MAE. "
        "Predicted-EOL stability was effectively unchanged, and median-RUL saturation improved only marginally. "
        "This temporal-consistency experiment is therefore an exploratory negative result.\n\n"
        "The original shared-risk discrete-time neural survival model remains the selected neural model; this decision does not replace the neural network with the linear baseline. "
        "No additional architecture or regularization tuning should use these same outer-test folds. The next engineering step is a deterministic inference bundle.\n"
    )


def _report(path: Path, result: TemporalConsistencySearchResult, comparison: pd.DataFrame, pair_summary: pd.DataFrame, pair_metrics: pd.DataFrame, saturation: pd.DataFrame, stability: pd.DataFrame, focus: pd.DataFrame) -> None:
    path.write_text(
        "# Exploratory temporal-consistency shared-risk survival experiment\n\n"
        "This controlled experiment freezes each fold's selected shared-risk feature set, architecture, preprocessing, baseline-hazard initialization, learning rate, dropout, weight decay, and seed. Only the training-only temporal lambda varies. Validation NLL is unregularized; outer-test rows are evaluated only after selection. Conclusions are exploratory.\n\n"
        "## Selected lambda by fold\n\n" + _markdown_table(result.fold_metrics[["fold_number", "selected_lambda_id", "selected_temporal_lambda", "selected_candidate_id", "best_epoch", "best_validation_nll", "weighted_test_nll", "event_landmark_mae_expected_rul", "event_landmark_mae_median_rul"]]) + "\n\n"
        "## Lambda-zero reproduction\n\n" + _markdown_table(result.reproduction) + "\n\n"
        "## Five-model comparison\n\n" + _markdown_table(comparison.loc[comparison.statistic.isin(["fold_mean", "fold_sample_sd"]) & comparison.metric.isin(["weighted_test_nll", "event_landmark_expected_rul_mae", "event_landmark_expected_rul_bias", "event_landmark_median_rul_mae", "event_landmark_median_rul_bias", "known_status_brier_score"])]) + "\n\n"
        "## Scalar-risk temporal diagnostics\n\n" + _markdown_table(pair_summary) + "\n\n"
        "### Per-battery violation counts and magnitudes\n\n" + _markdown_table(pair_metrics) + "\n\n"
        "## Predicted-EOL stability\n\n" + _markdown_table(stability) + "\n\n"
        "## Median-RUL saturation\n\n" + _markdown_table(saturation) + "\n\n"
        "## B0045/B0051 post-hoc results\n\n" + _markdown_table(focus) + "\n\n"
        "Predicted-EOL stability and B0045/B0051 are post-hoc diagnostics only; censored follow-up is not treated as actual RUL.\n\n"
        + _conclusion() + "\n"
        "![Validation NLL](images/ml_temporal_consistency_survival/validation_nll_by_lambda_and_fold.png)\n\n![Selected lambda](images/ml_temporal_consistency_survival/selected_lambda_by_fold.png)\n\n![Test NLL](images/ml_temporal_consistency_survival/test_nll_comparison.png)\n\n![Risk trajectories](images/ml_temporal_consistency_survival/scalar_risk_trajectories_event_batteries.png)\n",
        encoding="utf-8",
    )


def _artifact_key_columns(frame: pd.DataFrame) -> list[str]:
    candidates = ("fold_number", "lambda_id", "battery_id", "prediction_cycle")
    return [column for column in candidates if column in frame.columns]


def _assert_artifact_match(existing_path: Path, regenerated_path: Path, *, tolerance: float = NUMERICAL_TOLERANCE) -> None:
    """Reject numerical drift before replacing an established experiment artifact."""
    if not existing_path.is_file():
        raise FileNotFoundError(f"cannot verify regeneration; existing artifact is missing: {existing_path}")
    existing, regenerated = pd.read_parquet(existing_path), pd.read_parquet(regenerated_path)
    if list(existing.columns) != list(regenerated.columns) or len(existing) != len(regenerated):
        raise RuntimeError(f"regenerated artifact schema differs: {existing_path.name}")
    keys = _artifact_key_columns(existing)
    if keys:
        existing = existing.sort_values(keys, kind="stable").reset_index(drop=True)
        regenerated = regenerated.sort_values(keys, kind="stable").reset_index(drop=True)
    for column in existing.columns:
        left, right = existing[column], regenerated[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            left_values, right_values = left.astype(float).to_numpy(), right.astype(float).to_numpy()
            if not np.array_equal(np.isnan(left_values), np.isnan(right_values)):
                raise RuntimeError(f"regenerated artifact differs in missing-value positions: {existing_path.name}/{column}")
            difference = np.abs(left_values - right_values)
            finite_difference = difference[np.isfinite(difference)]
            maximum = float(finite_difference.max()) if len(finite_difference) else 0.0
            if maximum > tolerance:
                raise RuntimeError(f"regenerated artifact differs by {maximum:.3g} (> {tolerance:g}): {existing_path.name}/{column}")
        elif not left.equals(right):
            raise RuntimeError(f"regenerated artifact differs in non-numerical column: {existing_path.name}/{column}")


def _publish_tree(source: Path, destination: Path) -> None:
    for file_path in source.rglob("*"):
        if file_path.is_file():
            target = destination / file_path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, target)


def _run_and_verify_regeneration(args: argparse.Namespace, landmarks: pd.DataFrame, config: TrainingConfig) -> TemporalConsistencySearchResult:
    """Regenerate in a temporary location, check all numeric outputs, then publish."""
    with tempfile.TemporaryDirectory(prefix="temporal-consistency-", dir="/tmp") as temporary:
        root = Path(temporary)
        generated = run_temporal_consistency_search(
            landmarks,
            shared_candidate_results_path=PROJECT_ROOT / "data/ml/shared_risk_candidate_results.parquet",
            shared_fold_metrics_path=PROJECT_ROOT / "data/ml/shared_risk_selected_fold_metrics.parquet",
            shared_oof_predictions_path=PROJECT_ROOT / "data/ml/shared_risk_selected_oof_predictions.parquet",
            model_directory=root / "models",
            candidate_results_path=root / "candidate_results.parquet",
            fold_metrics_path=root / "fold_metrics.parquet",
            oof_predictions_path=root / "oof_predictions.parquet",
            config=config,
        )
        pairs = (
            (args.candidate_results_path, root / "candidate_results.parquet"),
            (args.selected_fold_metrics_path, root / "fold_metrics.parquet"),
            (args.selected_oof_path, root / "oof_predictions.parquet"),
        )
        for existing, regenerated in pairs:
            _assert_artifact_match(existing, regenerated)
        for existing, regenerated in pairs:
            existing.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(regenerated, existing)
        _publish_tree(root / "models", args.model_directory)
        return generated


def main() -> None:
    args = parse_args()
    landmarks = pd.read_parquet(args.dataset_path)
    config = TrainingConfig(random_seed=args.random_seed, maximum_epochs=args.maximum_epochs, early_stopping_patience=args.early_stopping_patience)
    result = _run_and_verify_regeneration(args, landmarks, config)
    previous_oof = pd.read_parquet(PROJECT_ROOT / "data/ml/neural_survival_selected_oof_predictions.parquet")
    previous_metrics = pd.read_parquet(PROJECT_ROOT / "data/ml/neural_survival_selected_fold_metrics.parquet")
    shared_oof = pd.read_parquet(PROJECT_ROOT / "data/ml/shared_risk_selected_oof_predictions.parquet")
    shared_metrics = pd.read_parquet(PROJECT_ROOT / "data/ml/shared_risk_selected_fold_metrics.parquet")
    baseline_oof = pd.read_parquet(PROJECT_ROOT / "data/ml/survival_baseline_oof_predictions.parquet")
    baseline_comparison = pd.read_parquet(PROJECT_ROOT / "data/ml/survival_model_comparison.parquet")
    frames = _model_prediction_frames(result.oof_predictions, shared_oof, previous_oof, baseline_oof)
    folds = _verify_fold_reuse(landmarks, frames, config)
    comparison = _comparison_frame(landmarks, frames, result.fold_metrics, shared_metrics, previous_metrics, baseline_comparison, folds)
    pair_metrics, pair_summary = _risk_diagnostics(result.oof_predictions, landmarks)
    saturation = pd.DataFrame([{"model": PLOT_CONFIGURATION.display_names[key], "median_rul_200_cycle_saturation": value.predicted_median_rul.astype(float).ge(200 - 1e-9).mean()} for key, value in frames.items()])
    stability_rows, focus_rows = [], []
    for model in (TEMPORAL_MODEL, SHARED_RISK_MODEL, PREVIOUS_MODEL):
        battery = calculate_battery_metrics(join_oof_predictions(landmarks, frames[model]))
        stability_rows.append({"model": PLOT_CONFIGURATION.display_names[model], "mean_expected_eol_std": battery.predicted_eol_expected_std.mean(), "mean_expected_eol_range": battery.predicted_eol_expected_range.mean(), "mean_median_eol_std": battery.predicted_eol_median_std.mean(), "mean_median_eol_range": battery.predicted_eol_median_range.mean()})
        focus_rows.append(battery.loc[battery.battery_id.isin(("B0045", "B0051"))].assign(model=PLOT_CONFIGURATION.display_names[model]))
    focus = pd.concat(focus_rows, ignore_index=True)[["model", "battery_id", "event_observed", "expected_rul_mae", "expected_rul_bias", "median_rul_mae", "median_rul_bias", "predicted_eol_expected_range", "predicted_eol_median_range"]]
    _plots(args.plot_directory, result, comparison, frames, landmarks, pair_metrics)
    _report(args.report_path, result, comparison, pair_summary, pair_metrics, saturation, pd.DataFrame(stability_rows), focus)
    print(result.fold_metrics[["fold_number", "selected_lambda_id", "selected_temporal_lambda", "weighted_test_nll"]].to_string(index=False))
    print(result.reproduction.to_string(index=False))


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    main()
