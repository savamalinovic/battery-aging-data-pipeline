from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import pipeline.ml.batch_neural_survival_inference as batch


def metadata() -> pd.DataFrame:
    return pd.DataFrame({
        "battery_id": ["B1"], "experiment_group": ["a"],
        "termination_type": ["normal"], "ambient_temperature_c": [24.0],
        "discharge_profile_type": ["constant_current"],
        "discharge_current_a": [1.0], "cutoff_voltage_v": [2.7],
    })


def health() -> pd.DataFrame:
    return pd.DataFrame({
        "battery_id": ["B1"] * 5,
        "original_discharge_cycle_number": [1, 2, 3, 4, 5],
        "capacity_ah": [2.0, 1.99, 1.98, 1.97, 1.96],
        "avg_temperature": [20.0] * 5,
        "voltage_drop": [0.1] * 5,
        "duration_seconds": [100.0] * 5,
    })


def fake_inference(_, rows, *, include_calibrated_warning=False):
    values = pd.DataFrame({
        "battery_id": rows.battery_id, "prediction_cycle": rows.prediction_cycle,
        "primary_policy": "uncalibrated", "warning_policy": pd.NA,
        "predicted_expected_rul": 10.0, "predicted_median_rul": 10.0,
        "predicted_rul_q25": 5.0, "predicted_event_cycle": rows.prediction_cycle + 10.0,
        "predicted_event_probability_10": 0.1, "predicted_event_probability_20": 0.2,
        "predicted_event_probability_50": 0.3, "predicted_event_probability_100": 0.4,
        "predicted_event_probability_200": 0.5, "expected_rul_model_mean": 10.0,
        "expected_rul_model_std": 1.0, "expected_rul_model_min": 9.0,
        "expected_rul_model_max": 11.0,
        "model_spread_label": "model_disagreement_not_confidence_interval",
    })
    if include_calibrated_warning:
        values["warning_expected_rul"] = 9.0
    return type("Result", (), {"predictions": values})()


@pytest.fixture
def paths(tmp_path):
    health_path = tmp_path / "health.parquet"
    metadata_path = tmp_path / "metadata.csv"
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text("{}", encoding="utf-8")
    health().to_parquet(health_path, index=False)
    metadata().to_csv(metadata_path, index=False)
    return health_path, metadata_path, bundle, tmp_path / "predictions.parquet", tmp_path / "eligibility.parquet"


@pytest.fixture
def fake_runtime(monkeypatch):
    monkeypatch.setattr(batch, "load_neural_survival_bundle", lambda _: object())
    monkeypatch.setattr(batch, "required_inference_features", lambda _: ("capacity_ah", "discharge_profile_type"))
    monkeypatch.setattr(batch, "run_neural_survival_inference", fake_inference)


def test_batch_selects_exact_features_and_labels_outputs(paths, fake_runtime, monkeypatch):
    captured = {}
    def capture(bundle, rows, **kwargs):
        captured["columns"] = list(rows.columns)
        return fake_inference(bundle, rows, **kwargs)
    monkeypatch.setattr(batch, "run_neural_survival_inference", capture)
    health_path, metadata_path, bundle, output, eligibility = paths
    summary = batch.run_batch_neural_survival_inference(
        health_path=health_path, metadata_path=metadata_path, bundle_directory=bundle,
        output_path=output, eligibility_output_path=eligibility,
    )
    saved = pd.read_parquet(output)
    assert captured["columns"] == ["battery_id", "prediction_cycle", "capacity_ah", "discharge_profile_type"]
    assert summary.prediction_row_count == 1
    assert set(saved.prediction_source) == {batch.PREDICTION_SOURCE}
    assert set(saved.evaluation_notice) == {batch.EVALUATION_NOTICE}
    assert not {"actual_rul", "fold_number", "prediction_error"}.intersection(saved.columns)


def test_optional_warning_preserves_primary_columns(paths, fake_runtime):
    health_path, metadata_path, bundle, output, eligibility = paths
    batch.run_batch_neural_survival_inference(health_path=health_path, metadata_path=metadata_path, bundle_directory=bundle, output_path=output, eligibility_output_path=eligibility)
    plain = pd.read_parquet(output)
    batch.run_batch_neural_survival_inference(health_path=health_path, metadata_path=metadata_path, bundle_directory=bundle, output_path=output, eligibility_output_path=eligibility, include_calibrated_warning=True, overwrite=True)
    warned = pd.read_parquet(output)
    assert "warning_expected_rul" in warned
    pd.testing.assert_frame_equal(plain.loc[:, list(batch.PREDICTION_REQUIRED_COLUMNS)], warned.loc[:, list(batch.PREDICTION_REQUIRED_COLUMNS)])


def test_overwrite_is_refused_and_deterministic_reruns_match(paths, fake_runtime):
    health_path, metadata_path, bundle, output, eligibility = paths
    args = dict(health_path=health_path, metadata_path=metadata_path, bundle_directory=bundle, output_path=output, eligibility_output_path=eligibility)
    batch.run_batch_neural_survival_inference(**args)
    with pytest.raises(FileExistsError):
        batch.run_batch_neural_survival_inference(**args)
    first = pd.read_parquet(output)
    batch.run_batch_neural_survival_inference(**args, overwrite=True)
    pd.testing.assert_frame_equal(first, pd.read_parquet(output))


def test_second_publication_failure_restores_both_previous_outputs(paths, fake_runtime, monkeypatch):
    health_path, metadata_path, bundle, output, eligibility = paths
    output.write_bytes(b"old prediction")
    eligibility.write_bytes(b"old eligibility")
    original_replace = batch.os.replace
    promotions = 0
    def fail_second_promotion(source, target):
        nonlocal promotions
        if Path(source).name.startswith(".eligibility.parquet.tmp-") and Path(target) == eligibility:
            promotions += 1
            raise OSError("second publish failed")
        return original_replace(source, target)
    monkeypatch.setattr(batch.os, "replace", fail_second_promotion)
    with pytest.raises(OSError, match="second publish failed"):
        batch.run_batch_neural_survival_inference(health_path=health_path, metadata_path=metadata_path, bundle_directory=bundle, output_path=output, eligibility_output_path=eligibility, overwrite=True)
    assert output.read_bytes() == b"old prediction"
    assert eligibility.read_bytes() == b"old eligibility"
