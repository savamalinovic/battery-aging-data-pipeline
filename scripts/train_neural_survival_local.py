"""Train the exploratory neural survival model with grouped cross-validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.ml.train_neural_survival import (
    FOLD_METRIC_COLUMNS,
    RANDOM_SEED,
    CrossValidationResult,
    TrainingConfig,
    train_grouped_cross_validation,
)


DATASET_PATH = PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet"
OOF_PREDICTIONS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_oof_predictions.parquet"
)
FOLD_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_fold_metrics.parquet"
)
TRAINING_HISTORY_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_training_history.parquet"
)
MODEL_DIRECTORY = PROJECT_ROOT / "models/neural_survival"
REPORT_PATH = PROJECT_ROOT / "docs/ml_neural_survival_results.md"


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


def _fold_assignments(result: CrossValidationResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "fold": fold.fold_number,
                "train batteries": ", ".join(fold.train_battery_ids),
                "validation batteries": ", ".join(
                    fold.validation_battery_ids
                ),
                "test batteries": ", ".join(fold.test_battery_ids),
            }
            for fold in result.folds
        ]
    )


def _aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "weighted_test_nll",
        "event_landmark_mae_expected_rul",
        "event_landmark_mae_median_rul",
        "best_epoch",
        "best_validation_loss",
    ]
    return pd.DataFrame(
        {
            "exploratory metric": metric_columns,
            "mean": [metrics[column].mean() for column in metric_columns],
            "sample standard deviation": [
                metrics[column].std(ddof=1) for column in metric_columns
            ],
        }
    )


def _history_summary(history: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for fold_number, fold_history in history.groupby("fold_number"):
        best = fold_history.loc[fold_history["is_best_epoch"]].iloc[0]
        rows.append(
            {
                "fold": int(fold_number),
                "epochs run": len(fold_history),
                "best epoch": int(best["epoch"]),
                "first train NLL": fold_history.iloc[0]["training_loss"],
                "final train NLL": fold_history.iloc[-1]["training_loss"],
                "first validation NLL": fold_history.iloc[0][
                    "validation_loss"
                ],
                "best validation NLL": best["validation_loss"],
                "final validation NLL": fold_history.iloc[-1][
                    "validation_loss"
                ],
            }
        )
    return pd.DataFrame(rows)


def _crash_group_results(
    dataset: pd.DataFrame, predictions: pd.DataFrame
) -> pd.DataFrame:
    metadata = dataset.loc[
        :,
        [
            "battery_id",
            "prediction_cycle",
            "termination_type",
            "sample_weight",
        ],
    ].copy()
    metadata["battery_id"] = metadata["battery_id"].astype(str)
    merged = predictions.merge(
        metadata,
        on=["battery_id", "prediction_cycle"],
        how="left",
        validate="one_to_one",
    )
    crash = merged.loc[merged["termination_type"].eq("software_crash")].copy()
    crash["absolute_error_expected_rul"] = np.abs(
        crash["predicted_restricted_expected_rul"]
        - crash["remaining_observed_duration"]
    )
    crash["absolute_error_median_rul"] = np.abs(
        crash["predicted_median_rul"]
        - crash["remaining_observed_duration"]
    )
    rows: list[dict[str, object]] = []
    for battery_id, battery in crash.groupby("battery_id", sort=True):
        weights = battery["sample_weight"].to_numpy(dtype=float)
        rows.append(
            {
                "battery": battery_id,
                "fold": int(battery["fold_number"].iloc[0]),
                "event observed": bool(battery["event_observed"].iloc[0]),
                "landmarks": len(battery),
                "weighted expected-RUL MAE": np.average(
                    battery["absolute_error_expected_rul"], weights=weights
                ),
                "weighted median-RUL MAE": np.average(
                    battery["absolute_error_median_rul"], weights=weights
                ),
                "mean predicted P(event by 200)": np.average(
                    battery["event_probability_200"], weights=weights
                ),
            }
        )
    return pd.DataFrame(rows)


def write_results_report(
    dataset: pd.DataFrame,
    result: CrossValidationResult,
    output_path: Path = REPORT_PATH,
) -> None:
    """Write the exploratory grouped-CV result summary."""
    fold_metrics = result.fold_metrics.loc[:, FOLD_METRIC_COLUMNS].copy()
    crash_results = _crash_group_results(dataset, result.oof_predictions)
    lines = [
        "# Exploratory neural survival grouped cross-validation",
        "",
        "## Scope and interpretation",
        "",
        "All performance values below are **exploratory metrics** from "
        "battery-grouped out-of-fold evaluation. No final all-data deployment "
        "model was trained, and no dashboard or AWS behavior was changed.",
        "",
        "The dataset contains **368 landmarks but only 27 independent "
        "batteries** (10 event batteries and 17 censored batteries). The 368 "
        "landmarks are repeated observations within batteries; they are not "
        "368 independent batteries or experiments.",
        "",
        "## Fold assignments",
        "",
        "Splits were stratified at battery level with seed 42. Every battery "
        "appears in exactly one outer test fold, each test fold contains "
        "exactly two event batteries, and train, validation, and test battery "
        "IDs are disjoint within every fold. The StandardScaler for each fold "
        "was fit only on that fold's inner-training batteries.",
        "",
        _markdown_table(_fold_assignments(result)),
        "",
        "## Exploratory fold metrics",
        "",
        "Weighted NLL and event-landmark MAE give each battery equal total "
        "influence through the landmark `sample_weight`. RUL MAE excludes "
        "censored landmarks because their true event times are unknown. "
        "Expected RUL is restricted to the 200-cycle modeled horizon, and "
        "predictions were not clipped to observed remaining duration.",
        "",
        _markdown_table(fold_metrics),
        "",
        "## Exploratory aggregate mean and standard deviation",
        "",
        _markdown_table(_aggregate_metrics(fold_metrics)),
        "",
        "The standard deviation is the sample standard deviation across the "
        "five outer folds. With only two event batteries per test fold, it "
        "should be read as instability across these particular held-out "
        "groups, not as a precise population uncertainty estimate.",
        "",
        "## Training-history behavior",
        "",
        _markdown_table(_history_summary(result.training_history)),
        "",
        "Every epoch's full-batch weighted training and validation NLL is "
        "stored. Early stopping monitored weighted validation NLL with "
        "patience 50 and minimum improvement 0.0001; each checkpoint restores "
        "the lowest recorded validation-loss state before test prediction.",
        "",
        "## Software-crash battery results",
        "",
        _markdown_table(crash_results),
        "",
        "Software-crash termination was not treated as an event definition. "
        "These batteries entered evaluation with the independently audited "
        "`event_observed` label in the landmark dataset.",
        "",
        "## Limitations",
        "",
        "- The evidence base is 27 batteries and only 10 observed event "
        "batteries, despite 368 correlated landmark rows.",
        "- Each outer test fold has only two event batteries, so RUL MAE can "
        "change sharply with the identities and trajectory lengths held out.",
        "- Neural optimization and early stopping on small validation groups "
        "can select idiosyncratic epochs; fold dispersion is therefore "
        "substantively important.",
        "- Expected RUL is restricted to 200 cycles and does not extrapolate "
        "the survival tail beyond the model horizon.",
        "- Median RUL is quantized to 10-cycle interval boundaries and returns "
        "200 when modeled survival never falls to 0.5.",
        "- This experiment does not establish calibration, external "
        "generalization, clinical/operational utility, or production "
        "readiness. It should be compared with simpler grouped survival "
        "baselines on additional batteries before deployment decisions.",
        "",
        "## Reproducibility and artifacts",
        "",
        "- Python, NumPy, and PyTorch seed: `42`.",
        "- Optimizer: `AdamW` (`learning_rate=0.001`, "
        "`weight_decay=0.001`).",
        "- Full-batch maximum: 500 epochs; deterministic CPU operations were "
        "requested where supported.",
        "- Five fold checkpoints and five training-only scalers are under "
        "`models/neural_survival/`.",
        "- OOF predictions, fold metrics, and per-epoch histories are under "
        "`data/ml/`.",
        "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=DATASET_PATH)
    parser.add_argument(
        "--oof-predictions-path", type=Path, default=OOF_PREDICTIONS_PATH
    )
    parser.add_argument(
        "--fold-metrics-path", type=Path, default=FOLD_METRICS_PATH
    )
    parser.add_argument(
        "--training-history-path", type=Path, default=TRAINING_HISTORY_PATH
    )
    parser.add_argument(
        "--model-directory", type=Path, default=MODEL_DIRECTORY
    )
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = pd.read_parquet(args.dataset_path)
    config = TrainingConfig(random_seed=args.random_seed)
    result = train_grouped_cross_validation(
        dataset,
        model_directory=args.model_directory,
        oof_predictions_path=args.oof_predictions_path,
        fold_metrics_path=args.fold_metrics_path,
        training_history_path=args.training_history_path,
        config=config,
    )
    write_results_report(dataset, result, args.report_path)
    print(
        f"Wrote {len(result.oof_predictions):,} OOF predictions to "
        f"{args.oof_predictions_path}"
    )
    print(f"Wrote fold metrics to {args.fold_metrics_path}")
    print(f"Wrote training histories to {args.training_history_path}")
    print(
        f"Wrote {len(result.checkpoint_paths)} checkpoints and "
        f"{len(result.scaler_paths)} scalers to {args.model_directory}"
    )
    print(f"Wrote exploratory results report to {args.report_path}")
    print(
        "Mean exploratory weighted test NLL: "
        f"{result.fold_metrics['weighted_test_nll'].mean():.4f}"
    )


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    main()
