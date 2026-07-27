#!/usr/bin/env python3
"""Run local production batch inference with the frozen survival ensemble."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.ml.batch_neural_survival_inference import (
    run_batch_neural_survival_inference,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--health-path", type=Path, default=Path("data/cleaned/discharge_cycles_health.parquet"))
    parser.add_argument("--metadata-path", type=Path, default=Path("configs/battery_experiment_metadata.csv"))
    parser.add_argument("--bundle-directory", type=Path, default=Path("models/neural_survival_inference_bundle"))
    parser.add_argument("--output-path", type=Path, default=Path("data/ml/neural_survival_batch_predictions.parquet"))
    parser.add_argument("--eligibility-output-path", type=Path, default=Path("data/ml/neural_survival_batch_eligibility.parquet"))
    parser.add_argument("--mode", choices=("latest", "all_landmarks"), default="latest")
    parser.add_argument("--landmark-stride", type=int, default=5)
    parser.add_argument("--include-calibrated-warning", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = run_batch_neural_survival_inference(
            health_path=args.health_path,
            metadata_path=args.metadata_path,
            bundle_directory=args.bundle_directory,
            output_path=args.output_path,
            eligibility_output_path=args.eligibility_output_path,
            mode=args.mode,
            landmark_stride=args.landmark_stride,
            include_calibrated_warning=args.include_calibrated_warning,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"batch inference failed: {exc}", file=sys.stderr)
        return 2
    print(
        "batch inference complete: "
        f"input_batteries={summary.input_battery_count} "
        f"eligible={summary.eligible_battery_count} "
        f"excluded={summary.excluded_battery_count} "
        f"prediction_rows={summary.prediction_row_count} "
        f"mode={summary.prediction_mode}"
    )
    print(f"predictions={summary.output_path}")
    print(f"eligibility={summary.eligibility_output_path}")
    print(f"bundle_manifest_sha256={summary.bundle_manifest_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
