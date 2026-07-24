"""Generate the fold-4 neural-survival post-hoc error diagnostic."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault(
    "MPLCONFIGDIR", "/tmp/nasa-battery-fold4-diagnostic-matplotlib"
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.ml.diagnose_neural_survival_errors import (
    DIAGNOSTIC_BATTERIES,
    HORIZONS,
    PROTOCOL_COLUMNS,
    DiagnosticResult,
    assert_survival_artifact_invariants,
    fold_role_counts,
    load_checkpoint,
    load_json,
    load_scaler,
    run_diagnostics,
)
from pipeline.ml.build_survival_dataset import build_survival_dataset
from scripts.audit_survival_cohort import build_survival_cohort_audit


LANDMARKS_PATH = PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet"
PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "data/ml/neural_survival_selected_oof_predictions.parquet"
)
SELECTED_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_selected_fold_metrics.parquet"
)
ARCHITECTURE_SEARCH_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_architecture_search.parquet"
)
COHORT_AUDIT_PATH = (
    PROJECT_ROOT / "data/quality/survival_cohort_audit.parquet"
)
EVENT_QUALITY_AUDIT_PATH = (
    PROJECT_ROOT / "data/quality/eol_event_quality_audit.parquet"
)
EVENT_CANDIDATES_PATH = (
    PROJECT_ROOT / "data/quality/eol_event_quality_candidates.parquet"
)
HEALTH_CYCLES_PATH = (
    PROJECT_ROOT / "data/cleaned/discharge_cycles_health.parquet"
)
HEALTH_QUALITY_PATH = (
    PROJECT_ROOT / "data/quality/health_quality_summary.parquet"
)
METADATA_PATH = PROJECT_ROOT / "configs/battery_experiment_metadata.csv"
FOLD_DIRECTORY = PROJECT_ROOT / "models/neural_survival_selected/fold_4"
MODEL_METADATA_PATH = FOLD_DIRECTORY / "model_config_metadata.json"
CHECKPOINT_PATH = FOLD_DIRECTORY / "selected_model_checkpoint.pt"
SCALER_PATH = FOLD_DIRECTORY / "fitted_scaler.joblib"

DIAGNOSTIC_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_fold4_diagnostic.parquet"
)
FEATURE_SHIFT_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_fold4_feature_shift.parquet"
)
COMPARATORS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_fold4_comparators.parquet"
)
REPORT_PATH = PROJECT_ROOT / "docs/ml_neural_survival_fold4_diagnostic.md"
PLOT_DIRECTORY = (
    PROJECT_ROOT / "docs/images/ml_neural_survival_fold4_diagnostic"
)

COLORS = {
    "actual": "#202020",
    "expected": "#2878B5",
    "median": "#E07A1F",
    "first": "#8E44AD",
    "final": "#2A9D68",
    "shift": "#C44E52",
    "train": "#2878B5",
    "validation": "#E07A1F",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landmarks-path", type=Path, default=LANDMARKS_PATH)
    parser.add_argument(
        "--predictions-path", type=Path, default=PREDICTIONS_PATH
    )
    parser.add_argument(
        "--selected-metrics-path",
        type=Path,
        default=SELECTED_METRICS_PATH,
    )
    parser.add_argument(
        "--architecture-search-path",
        type=Path,
        default=ARCHITECTURE_SEARCH_PATH,
    )
    parser.add_argument(
        "--cohort-audit-path", type=Path, default=COHORT_AUDIT_PATH
    )
    parser.add_argument(
        "--event-quality-audit-path",
        type=Path,
        default=EVENT_QUALITY_AUDIT_PATH,
    )
    parser.add_argument(
        "--event-candidates-path",
        type=Path,
        default=EVENT_CANDIDATES_PATH,
    )
    parser.add_argument(
        "--health-cycles-path", type=Path, default=HEALTH_CYCLES_PATH
    )
    parser.add_argument(
        "--health-quality-path", type=Path, default=HEALTH_QUALITY_PATH
    )
    parser.add_argument("--metadata-path", type=Path, default=METADATA_PATH)
    parser.add_argument(
        "--model-metadata-path", type=Path, default=MODEL_METADATA_PATH
    )
    parser.add_argument(
        "--checkpoint-path", type=Path, default=CHECKPOINT_PATH
    )
    parser.add_argument("--scaler-path", type=Path, default=SCALER_PATH)
    parser.add_argument(
        "--diagnostic-path", type=Path, default=DIAGNOSTIC_PATH
    )
    parser.add_argument(
        "--feature-shift-path", type=Path, default=FEATURE_SHIFT_PATH
    )
    parser.add_argument(
        "--comparators-path", type=Path, default=COMPARATORS_PATH
    )
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--plot-directory", type=Path, default=PLOT_DIRECTORY
    )
    parser.add_argument(
        "--reproduction-tolerance", type=float, default=1e-6
    )
    return parser.parse_args()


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


def _post_hoc_title(title: str) -> str:
    return title + "\nPost-hoc test-set diagnosis; not model selection"


def _plot_rul_trajectory(
    diagnostic: pd.DataFrame, battery_id: str, output_path: Path
) -> None:
    battery = diagnostic.loc[
        diagnostic["battery_id"].eq(battery_id)
    ].sort_values("prediction_cycle")
    x = battery["prediction_cycle"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ax.plot(
        x,
        battery["actual_remaining_duration"],
        color=COLORS["actual"],
        linewidth=2.2,
        marker="o",
        label="Actual RUL",
    )
    ax.plot(
        x,
        battery["predicted_restricted_expected_rul"],
        color=COLORS["expected"],
        linewidth=1.8,
        marker="s",
        label="Predicted restricted expected RUL",
    )
    ax.plot(
        x,
        battery["predicted_median_rul"],
        color=COLORS["median"],
        linewidth=1.8,
        marker="^",
        label="Predicted median RUL",
    )
    ax.axhline(
        200,
        color="#777777",
        linestyle=":",
        linewidth=1.2,
        label="200-cycle model horizon",
    )
    ax.set_title(_post_hoc_title(f"{battery_id} predicted versus actual RUL"))
    ax.set_xlabel("Prediction cycle")
    ax.set_ylabel("Remaining cycles")
    ax.set_ylim(bottom=0, top=210)
    ax.grid(True, alpha=0.8)
    ax.legend(loc="best")
    _save_figure(fig, output_path)


def _plot_survival_curves(
    result: DiagnosticResult,
    battery_id: str,
    output_path: Path,
) -> None:
    curves = result.survival_curves.loc[
        result.survival_curves["battery_id"].eq(battery_id)
    ]
    diagnostics = result.landmark_diagnostic.loc[
        result.landmark_diagnostic["battery_id"].eq(battery_id)
    ].sort_values("prediction_cycle")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    for ax, position, row in zip(
        axes, ("first", "final"), (diagnostics.iloc[0], diagnostics.iloc[-1])
    ):
        curve = curves.loc[curves["landmark_position"].eq(position)]
        x = np.concatenate(
            ([0.0], curve["future_cycles"].to_numpy(dtype=float))
        )
        y = np.concatenate(
            ([1.0], curve["survival_probability"].to_numpy(dtype=float))
        )
        ax.step(
            x,
            y,
            where="post",
            color=COLORS[position],
            linewidth=2.0,
            label=f"{position.title()} landmark survival",
        )
        ax.axvline(
            float(row["actual_remaining_duration"]),
            color=COLORS["actual"],
            linewidth=1.8,
            label="Actual event time",
        )
        ax.axvline(
            float(row["predicted_median_rul"]),
            color=COLORS["median"],
            linestyle="--",
            linewidth=1.6,
            label="Predicted median RUL",
        )
        ax.axvline(
            float(row["predicted_restricted_expected_rul"]),
            color=COLORS["expected"],
            linestyle="-.",
            linewidth=1.6,
            label="Restricted expected RUL",
        )
        for horizon in HORIZONS:
            ax.axvline(
                horizon,
                color="#BBBBBB",
                linewidth=0.65,
                linestyle=":",
                zorder=0,
            )
        ax.set_title(
            f"{position.title()} landmark "
            f"(prediction cycle {int(row['prediction_cycle'])})"
        )
        ax.set_xlabel("Future cycles")
        ax.set_xlim(0, result.context.maximum_horizon)
        ax.set_xticks((0, *HORIZONS))
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.65)
    axes[0].set_ylabel("Probability event has not yet occurred")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02)
    )
    fig.suptitle(
        _post_hoc_title(f"{battery_id} first/final landmark survival curves"),
        y=1.03,
    )
    fig.subplots_adjust(bottom=0.20)
    _save_figure(fig, output_path)


def _plot_top_feature_shift(
    feature_shift: pd.DataFrame,
    battery_id: str,
    output_path: Path,
) -> None:
    shifted = (
        feature_shift.loc[
            feature_shift["comparison_group"].eq(battery_id)
        ]
        .nlargest(7, "maximum_absolute_training_scaled_z_score")
        .sort_values("maximum_absolute_training_scaled_z_score")
    )
    fig, ax = plt.subplots(figsize=(9.0, 5.1))
    ax.barh(
        shifted["feature_name"],
        shifted["maximum_absolute_training_scaled_z_score"],
        color=COLORS["shift"],
    )
    ax.axvline(2, color="#555555", linestyle="--", linewidth=1, label="|z|=2")
    ax.axvline(3, color="#222222", linestyle=":", linewidth=1, label="|z|=3")
    ax.set_xlabel("Maximum absolute z-score from fold-4 training scaler")
    ax.set_ylabel("Feature (original values transformed only for comparison)")
    ax.set_title(_post_hoc_title(f"{battery_id} largest feature shifts"))
    ax.grid(True, axis="x", alpha=0.7)
    ax.legend(loc="lower right")
    _save_figure(fig, output_path)


def _plot_event_battery_error_comparison(
    diagnostic: pd.DataFrame, output_path: Path
) -> None:
    summary = (
        diagnostic.groupby("battery_id", as_index=False, sort=True)
        .agg(
            expected_rul_mae=("expected_rul_error", lambda x: x.abs().mean()),
            median_rul_mae=("median_rul_error", lambda x: x.abs().mean()),
        )
        .sort_values("battery_id")
    )
    positions = np.arange(len(summary))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    ax.bar(
        positions - width / 2,
        summary["expected_rul_mae"],
        width,
        color=COLORS["expected"],
        label="Expected-RUL MAE",
    )
    ax.bar(
        positions + width / 2,
        summary["median_rul_mae"],
        width,
        color=COLORS["median"],
        label="Median-RUL MAE",
    )
    ax.set_xticks(positions, summary["battery_id"])
    ax.set_ylabel("Mean absolute error (cycles)")
    ax.set_title(_post_hoc_title("Fold-4 event-battery RUL error"))
    ax.grid(True, axis="y", alpha=0.75)
    ax.legend(loc="best")
    _save_figure(fig, output_path)


def _plot_protocol_representation(
    metadata: pd.DataFrame,
    result: DiagnosticResult,
    output_path: Path,
) -> None:
    roles = result.context.role_by_battery
    rows = []
    indexed = metadata.set_index("battery_id")
    for target in DIAGNOSTIC_BATTERIES:
        group = indexed.loc[target, "experiment_group"]
        for role in ("train", "validation"):
            ids = [
                battery
                for battery, battery_role in roles.items()
                if battery_role == role
            ]
            count = int(
                metadata.loc[
                    metadata["battery_id"].isin(ids)
                    & metadata["experiment_group"].eq(group)
                ].shape[0]
            )
            rows.append(
                {
                    "battery_id": target,
                    "role": role,
                    "same_group_count": count,
                }
            )
    frame = pd.DataFrame(rows)
    positions = np.arange(len(DIAGNOSTIC_BATTERIES))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.7, 4.9))
    for offset, role in ((-width / 2, "train"), (width / 2, "validation")):
        values = (
            frame.loc[frame["role"].eq(role)]
            .set_index("battery_id")
            .loc[list(DIAGNOSTIC_BATTERIES), "same_group_count"]
        )
        ax.bar(
            positions + offset,
            values,
            width,
            color=COLORS[role],
            label=f"Same-group {role} batteries",
        )
    ax.set_xticks(positions, DIAGNOSTIC_BATTERIES)
    ax.set_ylabel("Battery count")
    ax.set_title(_post_hoc_title("Fold-4 protocol-group representation"))
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", alpha=0.75)
    ax.legend(loc="best")
    _save_figure(fig, output_path)


def create_plots(
    result: DiagnosticResult,
    metadata: pd.DataFrame,
    output_directory: Path,
) -> list[Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    paths: list[Path] = []
    for battery_id in DIAGNOSTIC_BATTERIES:
        trajectory_path = (
            output_directory
            / f"{battery_id.lower()}_predicted_vs_actual_rul.png"
        )
        _plot_rul_trajectory(
            result.landmark_diagnostic, battery_id, trajectory_path
        )
        paths.append(trajectory_path)
        survival_path = (
            output_directory
            / f"{battery_id.lower()}_first_final_survival_curves.png"
        )
        _plot_survival_curves(result, battery_id, survival_path)
        paths.append(survival_path)
        shift_path = (
            output_directory / f"{battery_id.lower()}_top_feature_shift.png"
        )
        _plot_top_feature_shift(
            result.feature_shift, battery_id, shift_path
        )
        paths.append(shift_path)
    error_path = output_directory / "fold4_event_battery_error_comparison.png"
    _plot_event_battery_error_comparison(
        result.landmark_diagnostic, error_path
    )
    paths.append(error_path)
    protocol_path = output_directory / "protocol_representation_summary.png"
    _plot_protocol_representation(metadata, result, protocol_path)
    paths.append(protocol_path)
    return paths


def _format_markdown_value(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}"
    if isinstance(value, (list, tuple, np.ndarray)):
        return ", ".join(str(item) for item in value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(
    frame: pd.DataFrame,
    columns: Iterable[str] | None = None,
    *,
    labels: dict[str, str] | None = None,
) -> str:
    selected = frame.loc[:, list(columns) if columns is not None else frame.columns]
    headers = [
        (labels or {}).get(column, column) for column in selected.columns
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for values in selected.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(_format_markdown_value(value) for value in values)
            + " |"
        )
    return "\n".join(lines)


def _weighted_error_summary(diagnostic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for battery_id, battery in diagnostic.groupby("battery_id", sort=True):
        weights = battery["sample_weight"].to_numpy(dtype=float)
        rows.append(
            {
                "battery_id": battery_id,
                "landmarks": len(battery),
                "event_cycle": int(battery["event_cycle"].iloc[0]),
                "expected_bias": float(
                    np.average(battery["expected_rul_error"], weights=weights)
                ),
                "expected_mae": float(
                    np.average(
                        battery["expected_rul_error"].abs(), weights=weights
                    )
                ),
                "median_bias": float(
                    np.average(battery["median_rul_error"], weights=weights)
                ),
                "median_mae": float(
                    np.average(
                        battery["median_rul_error"].abs(), weights=weights
                    )
                ),
                "first_p10": float(battery["event_probability_10"].iloc[0]),
                "final_p10": float(battery["event_probability_10"].iloc[-1]),
                "expected_eol_range": float(
                    battery["predicted_expected_eol_cycle"].max()
                    - battery["predicted_expected_eol_cycle"].min()
                ),
                "median_200_fraction": float(
                    battery["predicted_median_rul"].eq(200).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _protocol_summary(
    metadata: pd.DataFrame, result: DiagnosticResult
) -> pd.DataFrame:
    indexed = metadata.set_index("battery_id")
    rows = []
    for target in DIAGNOSTIC_BATTERIES:
        target_row = indexed.loc[target]
        train = metadata.loc[
            metadata["battery_id"].isin(result.context.train_battery_ids)
        ]
        validation = metadata.loc[
            metadata["battery_id"].isin(
                result.context.validation_battery_ids
            )
        ]
        same_train = train.loc[
            train["experiment_group"].eq(target_row["experiment_group"])
        ]
        same_validation = validation.loc[
            validation["experiment_group"].eq(
                target_row["experiment_group"]
            )
        ]
        full_train = train.loc[
            train.apply(
                lambda row: all(
                    (
                        pd.isna(row[column])
                        and pd.isna(target_row[column])
                    )
                    or row[column] == target_row[column]
                    for column in PROTOCOL_COLUMNS
                ),
                axis=1,
            )
        ]
        rows.append(
            {
                "battery_id": target,
                "experiment_group": target_row["experiment_group"],
                "ambient_temperature_c": target_row[
                    "ambient_temperature_c"
                ],
                "discharge_current_a": target_row["discharge_current_a"],
                "cutoff_voltage_v": target_row["cutoff_voltage_v"],
                "termination_type": target_row["termination_type"],
                "same_group_train_ids": ", ".join(
                    same_train["battery_id"].astype(str)
                ),
                "same_group_validation_ids": ", ".join(
                    same_validation["battery_id"].astype(str)
                ),
                "exact_full_protocol_train_ids": ", ".join(
                    full_train["battery_id"].astype(str)
                ),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    result: DiagnosticResult,
    landmarks: pd.DataFrame,
    metadata: pd.DataFrame,
    report_path: Path,
    plot_paths: Sequence[Path],
) -> None:
    context = result.context
    roles = fold_role_counts(landmarks, context)
    error_summary = _weighted_error_summary(result.landmark_diagnostic)
    protocol_summary = _protocol_summary(metadata, result)
    top_shift = pd.concat(
        [
            result.feature_shift.loc[
                result.feature_shift["comparison_group"].eq(battery)
            ].nlargest(5, "maximum_absolute_training_scaled_z_score")
            for battery in DIAGNOSTIC_BATTERIES
        ],
        ignore_index=True,
    )
    selected_metric_columns = [
        "battery_id",
        "prediction_cycle",
        "event_cycle",
        "actual_remaining_duration",
        "predicted_restricted_expected_rul",
        "predicted_median_rul",
        "expected_rul_error",
        "median_rul_error",
        "predicted_expected_eol_cycle",
        "predicted_median_eol_cycle",
        *(f"event_probability_{horizon}" for horizon in HORIZONS),
        "sample_weight",
    ]
    target_evidence = result.target_evidence.copy()
    plot_links = "\n".join(
        f"- [{path.name}](images/{PLOT_DIRECTORY.name}/{path.name})"
        for path in plot_paths
    )
    report = f"""# Fold 4 neural-survival error diagnostic

> **Post-hoc test-set diagnosis only.** This analysis explains already reported
> out-of-fold errors. It was not used for model, feature, cohort, endpoint, or
> architecture selection and must not be used to retroactively improve the
> reported test result.

## Scope and invariants

The analysis loaded the selected fold-4 checkpoint and its already-fitted
training-only scaler. It did not call a training routine or fit/refit a scaler.
Neither diagnostic battery was excluded or relabeled. No dashboard, AWS, or
production-pipeline file was changed.

Before any diagnostic artifact was written, the cohort and landmark artifacts
were rebuilt in memory through `ml_health_filtered_usable_cycles_v1`.
Battery IDs, cohort status, event flags/dates, baselines, thresholds, landmark
keys/targets/weights, and all 11 features matched the existing artifacts.
Categorical and integer fields used strict equality; numeric fields used
absolute tolerance `1e-12` and zero relative tolerance.

The selected candidate is `{context.candidate_id}`: hidden layers
`{list(context.hidden_layers)}`, dropout `{context.dropout:g}`, learning rate
`{context.learning_rate:g}`, and `{context.parameter_count}` trainable
parameters. Its best validation NLL was `{context.best_validation_nll:.9g}` at
epoch `{context.best_epoch}`. Stored metadata explicitly records
`test_data_used_for_selection = {str(context.test_data_used_for_selection).lower()}`.

{_markdown_table(roles)}

- Training batteries: {", ".join(context.train_battery_ids)}
- Validation batteries: {", ".join(context.validation_battery_ids)}
- Test batteries: {", ".join(context.test_battery_ids)}
- Scaler fitting: training landmarks only; the loaded scaler has 239 training
  rows and the stored means/variances were rechecked against those rows.
- Model fitting: training batteries only.
- Early stopping: validation batteries only.
- Architecture selection: validation NLL only. The architecture-search row,
  selected-fold metrics, model metadata, and checkpoint agree.
- B0045 and B0051: test-only, so neither participated in scaler fitting,
  training, early stopping, or architecture selection.

## Fold-4 event-battery error

Both event batteries are systematically overestimated on average. More
importantly, short-term event risk moves in the wrong direction: the 10-cycle
event probability is high at the first landmark and collapses near the event.
Predicted EOL cycles are not temporally stable, and later median predictions
pin to the 200-cycle horizon.

{_markdown_table(error_summary)}

## Landmark-level diagnostic

Positive errors mean RUL was overestimated. Expected RUL is the restricted
mean through 200 cycles; no tail beyond 200 cycles is extrapolated.

{_markdown_table(result.landmark_diagnostic, selected_metric_columns)}

## Checkpoint reproduction

The checkpoint was reconstructed from stored metadata as an 11-input,
`{list(context.hidden_layers)}` hidden-layer network with
`{context.number_of_intervals}` conditional-hazard outputs. Logits, hazards,
survival, median RUL, restricted expected RUL, and all requested horizon
probabilities were regenerated without retraining. The largest absolute
difference from stored selected OOF predictions was
`{result.reproduction_tolerance:.9g}` (acceptance tolerance `1e-6`).

## Feature-distribution shift

The table below ranks each battery's five largest shifts by the maximum
absolute z-score produced by the **loaded fold-4 training-only scaler**.
`group_original_*` columns remain in physical/original feature units;
`group_scaled_*` and z-score columns are transformed values. The complete
11-feature × five-comparison-group table is in
`data/ml/neural_survival_fold4_feature_shift.parquet`.

{_markdown_table(top_shift, [
    "comparison_group",
    "feature_name",
    "train_original_mean",
    "train_original_std",
    "train_original_min",
    "train_original_max",
    "group_original_mean",
    "group_original_min",
    "group_original_max",
    "group_scaled_mean",
    "maximum_absolute_training_scaled_z_score",
    "fraction_outside_training_original_min_max",
    "fraction_absolute_training_scaled_z_gt_2",
    "fraction_absolute_training_scaled_z_gt_3",
])}

## Protocol representation

Metadata verifies B0045 is in the 4 °C, 1 A constant-current
`group_45_46_47_48` capacity-threshold experiment. B0051 is in the 4 °C, 2 A
constant-current `group_49_50_51_52` software-crash experiment. These facts
come from `configs/battery_experiment_metadata.csv`, not hardcoded inference.

{_markdown_table(protocol_summary)}

The experiment groups are represented in training (B0046/B0047 for B0045;
B0049 for B0051), and B0048 supplies an additional validation reference for
B0045's group. No training battery is an exact six-field match because cutoff
voltage is battery-specific within each group. This is partial protocol
coverage, not complete replication of either held-out battery's protocol.

## Target and event-quality evidence

The target below is the target actually used by
`survival_landmark_dataset.parquet`, traced through the survival-cohort audit
and health-filtered cycle timeline. The independent EOL audit is shown too
because its baseline construction differs for B0051. No event was relabeled.
The `ml_cycle_eligibility_policy` column names the authoritative ML timeline;
`comparison_audit_policy` names the independent anomaly-sensitive raw audit.

{_markdown_table(target_evidence)}

B0045's crossing at cycle 21 is its first health-filtered crossing and is
confirmed by the next usable capacities. The independent EOL audit flags that
cycle as `bad_capacity_jump`, makes it ineligible under that audit's rules, and
dates the persistent event at cycle 22. Because the subsequent values remain
below threshold, this one-cycle lineage discrepancy makes the target unusual
rather than unsupported. It is also earlier than B0046 (40), B0047 (29), and
validation battery B0048 (45).

B0051's first below-threshold usable cycle is cycle 1, but it rebounds and does
not pass persistence. The stored event at cycle 14 is confirmed by subsequent
usable measurements and has no event-cycle bad flags. However, the first
health-filtered capacity (0.643474 Ah) materially lowers the stored five-cycle
baseline, while the independent EOL audit reports a 1.075746 Ah baseline and
cycle-11 event. Combined with software-crash termination, this warrants manual
review; the crash alone does not invalidate the measurement-defined event.
B0049, the same-group training battery, has an even earlier stored event
(cycle 10), so B0051 is not uniquely early within its represented protocol.

## Comparators

Comparator selection was performed separately by closest protocol and by
Euclidean distance between per-battery mean vectors in the fold-4
training-scaled feature space. Only train/validation batteries were eligible.
Feature neighbor selection received no event indicator, event cycle, or RUL;
outcomes were attached after selection for description only. Neighbors are
descriptive and do not establish causation.

{_markdown_table(result.comparators)}

## Battery-specific conclusions

### B0045

- **Feature distribution shift? Yes, material.** The evidence is the ranked
  training-scaled z-scores and out-of-range fractions above, even though its
  broader experiment group is represented.
- **Protocol poorly represented? Partly, but not absent.** Two same-group
  batteries are in training and one is in validation; the exact 2.0 V
  six-field protocol is held out.
- **Event unusually early? Yes for its group.** Cycle 21 precedes group
  references at cycles 29, 40, and 45.
- **Target questionable? Some uncertainty; supported but unusual.** The cohort
  crossing is persistently confirmed, while the independent EOL audit flags
  cycle 21 as a capacity jump and moves the event to cycle 22.
- **Failure to increase short-term hazard? Yes.** The 10-cycle event
  probability falls from 0.973714 to 0.202874 while actual RUL falls from 16
  to 2 cycles.
- **200-cycle saturation? Yes after the first landmark.** Three of four median
  RUL values equal 200 and restricted means rise to 161-177 cycles. The
  horizon caps the reported RUL, but the low predicted event probability
  shows the deeper problem is the learned hazard response, not only the cap.
- **Overall category: combination of the above.** The dominant evidence is
  model generalization failure under a shifted held-out trajectory, with
  partial protocol/domain shift; target evidence is not the primary cause.

### B0051

- **Feature distribution shift? Yes, material.** Multiple features occupy
  extreme locations under the training-only scaler.
- **Protocol poorly represented? Partly, but not absent.** Same-group,
  same-temperature/current, software-crash battery B0049 is in training, but
  only one such training battery exists and the 2.5 V exact protocol is held
  out.
- **Event unusually early? Globally yes, protocol-conditionally no.** Cycle 14
  is early relative to most fold-4 training events, but B0049 fails at cycle
  10.
- **Target questionable? Important uncertainty.** Persistence supports the
  stored event, but baseline sensitivity, disagreement with the independent
  event audit, and crash termination justify manual review without automatic
  exclusion.
- **Failure to increase short-term hazard? Yes, strongly.** The 10-cycle event
  probability falls from 0.807209 to 0.006409 while actual RUL falls from 7
  to 1 cycle.
- **200-cycle saturation? Yes.** The final two median RUL values equal 200 and
  restricted means exceed 198 cycles. Again, the cap exposes rather than
  creates the inverted hazard response.
- **Overall category: combination of the above.** Model generalization/domain
  shift and target uncertainty all contribute; the evidence is insufficient
  to attribute the error primarily to the crash or to invalidate the target.

## Recommendations (not implemented)

### Corrections required because of a bug

No prediction-reproduction, split-leakage, scaler, or checkpoint bug was
found. The event-date discrepancy for B0045 and the differing B0051
baseline/event date between the cohort artifact and independent EOL audit are
explicit policy disagreements. They preserve important uncertainty but are
not automatically target bugs and are not a basis for changing this reported
test result.

### Optional modeling experiments

- Add protocol features or improve protocol encoding, preserving grouped
  evaluation.
- Compare a reduced feature set and a smaller architecture.
- Add monotonic or temporal-consistency regularization so predicted risk is
  discouraged from falling as degradation evidence accumulates.
- Treat software-crash batteries as a predeclared sensitivity cohort rather
  than automatically excluding them.
- Compare against a non-neural survival baseline.
- Revise event-quality policy only if independently justified and applied
  prospectively, never from these test errors.

### Data limitations code cannot solve

- Obtain more batteries from the 4 °C, 1 A and 4 °C, 2 A protocols, especially
  software-crash and battery-specific cutoff variants.
- One same-group training battery is not enough to characterize B0051's
  protocol variability or separate protocol effects from target uncertainty.

## Plots

{plot_links}

## Generated artifacts

- `data/ml/neural_survival_fold4_diagnostic.parquet`
- `data/ml/neural_survival_fold4_feature_shift.parquet`
- `data/ml/neural_survival_fold4_comparators.parquet`
- `docs/ml_neural_survival_fold4_diagnostic.md`
- `docs/images/ml_neural_survival_fold4_diagnostic/`
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    landmarks = pd.read_parquet(args.landmarks_path)
    predictions = pd.read_parquet(args.predictions_path)
    selected_metrics = pd.read_parquet(args.selected_metrics_path)
    architecture_search = pd.read_parquet(args.architecture_search_path)
    cohort_audit = pd.read_parquet(args.cohort_audit_path)
    event_quality_audit = pd.read_parquet(
        args.event_quality_audit_path
    )
    event_candidates = pd.read_parquet(args.event_candidates_path)
    health_cycles = pd.read_parquet(args.health_cycles_path)
    health_quality = pd.read_parquet(args.health_quality_path)
    metadata = pd.read_csv(args.metadata_path)
    model_metadata = load_json(args.model_metadata_path)
    checkpoint = load_checkpoint(args.checkpoint_path)
    scaler = load_scaler(args.scaler_path)

    regenerated_cohort = build_survival_cohort_audit(
        health_cycles,
        health_quality,
        metadata,
    )
    regenerated_landmarks = build_survival_dataset(
        health_cycles,
        regenerated_cohort,
        metadata,
    )
    assert_survival_artifact_invariants(
        cohort_audit,
        regenerated_cohort,
        landmarks,
        regenerated_landmarks,
    )

    result = run_diagnostics(
        landmarks=landmarks,
        stored_oof_predictions=predictions,
        selected_fold_metrics=selected_metrics,
        architecture_search=architecture_search,
        cohort_audit=cohort_audit,
        event_quality_audit=event_quality_audit,
        event_candidates=event_candidates,
        health_cycles=health_cycles,
        metadata=metadata,
        model_metadata=model_metadata,
        checkpoint=checkpoint,
        scaler=scaler,
        reproduction_tolerance=args.reproduction_tolerance,
    )

    for path in (
        args.diagnostic_path,
        args.feature_shift_path,
        args.comparators_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    result.landmark_diagnostic.to_parquet(
        args.diagnostic_path, index=False
    )
    result.feature_shift.to_parquet(args.feature_shift_path, index=False)
    result.comparators.to_parquet(args.comparators_path, index=False)
    plot_paths = create_plots(result, metadata, args.plot_directory)
    write_report(
        result, landmarks, metadata, args.report_path, plot_paths
    )

    print(
        f"Wrote {len(result.landmark_diagnostic)} landmark diagnostics to "
        f"{args.diagnostic_path}"
    )
    print(
        f"Wrote {len(result.feature_shift)} feature-shift rows to "
        f"{args.feature_shift_path}"
    )
    print(
        f"Wrote {len(result.comparators)} comparator rows to "
        f"{args.comparators_path}"
    )
    print(f"Wrote report to {args.report_path}")
    print(f"Wrote {len(plot_paths)} deterministic plots to {args.plot_directory}")
    print(
        "Maximum stored/checkpoint prediction difference: "
        f"{result.reproduction_tolerance:.9g}"
    )
    print("No model was retrained; no battery was excluded or relabeled.")


if __name__ == "__main__":
    main()
