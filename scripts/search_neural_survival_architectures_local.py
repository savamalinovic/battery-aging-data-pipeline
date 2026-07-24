"""Run leakage-safe fold-local neural survival architecture selection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.ml.search_neural_survival_architectures import (
    ARCHITECTURE_CANDIDATES,
    run_architecture_search,
    write_architecture_search_report,
)
from pipeline.ml.train_neural_survival import RANDOM_SEED, TrainingConfig


DATASET_PATH = PROJECT_ROOT / "data/ml/survival_landmark_dataset.parquet"
ARCHITECTURE_SEARCH_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_architecture_search.parquet"
)
SELECTED_FOLD_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_selected_fold_metrics.parquet"
)
SELECTED_OOF_PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "data/ml/neural_survival_selected_oof_predictions.parquet"
)
ORIGINAL_FOLD_METRICS_PATH = (
    PROJECT_ROOT / "data/ml/neural_survival_fold_metrics.parquet"
)
MODEL_DIRECTORY = PROJECT_ROOT / "models/neural_survival_selected"
REPORT_PATH = (
    PROJECT_ROOT / "docs/ml_neural_survival_architecture_search.md"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=DATASET_PATH)
    parser.add_argument(
        "--architecture-search-path",
        type=Path,
        default=ARCHITECTURE_SEARCH_PATH,
    )
    parser.add_argument(
        "--selected-fold-metrics-path",
        type=Path,
        default=SELECTED_FOLD_METRICS_PATH,
    )
    parser.add_argument(
        "--selected-oof-predictions-path",
        type=Path,
        default=SELECTED_OOF_PREDICTIONS_PATH,
    )
    parser.add_argument(
        "--original-fold-metrics-path",
        type=Path,
        default=ORIGINAL_FOLD_METRICS_PATH,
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
    original_fold_metrics = pd.read_parquet(
        args.original_fold_metrics_path
    )
    config = TrainingConfig(random_seed=args.random_seed)
    result = run_architecture_search(
        dataset,
        model_directory=args.model_directory,
        architecture_search_path=args.architecture_search_path,
        fold_metrics_path=args.selected_fold_metrics_path,
        oof_predictions_path=args.selected_oof_predictions_path,
        config=config,
        candidates=ARCHITECTURE_CANDIDATES,
    )
    write_architecture_search_report(
        dataset,
        result,
        original_fold_metrics,
        args.report_path,
    )

    print(
        f"Wrote {len(result.architecture_search)} candidate-fold results to "
        f"{args.architecture_search_path}"
    )
    print(
        f"Wrote {len(result.oof_predictions)} selected-model OOF predictions "
        f"to {args.selected_oof_predictions_path}"
    )
    print(f"Wrote selected fold metrics to {args.selected_fold_metrics_path}")
    print(
        f"Wrote {len(result.selected_checkpoint_paths)} selected fold artifact "
        f"sets under {args.model_directory}"
    )
    print(f"Wrote architecture-search report to {args.report_path}")
    print("Selected candidates:")
    print(
        result.fold_metrics.loc[
            :, ["fold_number", "selected_candidate_id"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    main()
