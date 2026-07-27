from __future__ import annotations

from pathlib import Path

import pandas as pd

from pipeline.ml.survival_inference_parity import (
    assert_training_landmark_feature_parity,
)


ROOT = Path(__file__).resolve().parents[1]


def test_historical_training_landmark_feature_parity():
    assert_training_landmark_feature_parity(
        pd.read_parquet(ROOT / "data/cleaned/discharge_cycles_health.parquet"),
        pd.read_csv(ROOT / "configs/battery_experiment_metadata.csv"),
        pd.read_parquet(ROOT / "data/ml/survival_landmark_dataset.parquet"),
    )
