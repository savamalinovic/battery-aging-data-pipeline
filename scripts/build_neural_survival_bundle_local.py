"""Build the immutable runtime bundle from the five frozen fold artifacts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.ml.build_neural_survival_bundle import build_neural_survival_bundle, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model-directory", type=Path, default=PROJECT_ROOT / "models/neural_survival_shared_risk_selected")
    parser.add_argument("--calibration-results-path", type=Path, default=PROJECT_ROOT / "data/ml/neural_survival_calibration_fold_results.parquet")
    parser.add_argument("--bundle-directory", type=Path, default=PROJECT_ROOT / "models/neural_survival_inference_bundle")
    args = parser.parse_args()
    bundle = build_neural_survival_bundle(args.source_model_directory, args.calibration_results_path, args.bundle_directory)
    print(f"bundle={bundle}")
    print(f"manifest_sha256={sha256_file(bundle / 'manifest.json')}")


if __name__ == "__main__":
    main()
