"""Static contract tests for the local frozen neural-survival image."""
from __future__ import annotations
import ast
import importlib.util
import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

def _load_verifier_module():
    spec = importlib.util.spec_from_file_location("neural_survival_docker_verifier", ROOT / "scripts" / "verify_neural_survival_docker_outputs.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def _prediction_frame(value: float = 12.5) -> pd.DataFrame:
    return pd.DataFrame({
        "battery_id": ["B0005"], "prediction_cycle": [100], "prediction_source": ["five_fold_ensemble_batch_inference"],
        "evaluation_notice": ["production_inference_not_oof_accuracy"], "primary_policy": ["uncalibrated_survival_ensemble"],
        "predicted_expected_rul": [value], "predicted_median_rul": [10.0], "predicted_rul_q25": [8.0],
        "predicted_event_cycle": [100.0 + value], "predicted_event_probability_10": [0.1], "predicted_event_probability_20": [0.2],
        "predicted_event_probability_50": [0.3], "predicted_event_probability_100": [0.4], "predicted_event_probability_200": [0.5],
        "expected_rul_model_mean": [value], "expected_rul_model_std": [0.2], "expected_rul_model_min": [12.0],
        "expected_rul_model_max": [13.0], "model_spread_label": ["model_disagreement_not_confidence_interval"],
    })

def _eligibility_frame() -> pd.DataFrame:
    return pd.DataFrame({"battery_id": ["B0005"], "status": ["eligible"], "reason": ["no_confirmed_endpoint_through_latest_usable_cycle"], "usable_cycle_count": [100], "observed_degradation_warning_cycle": pd.array([pd.NA], dtype="Int64")})

def _write_pair(directory: Path, predictions: pd.DataFrame, eligibility: pd.DataFrame) -> tuple[Path, Path]:
    prediction_path, eligibility_path = directory / "predictions.parquet", directory / "eligibility.parquet"
    predictions.to_parquet(prediction_path, index=False)
    eligibility.to_parquet(eligibility_path, index=False)
    return prediction_path, eligibility_path

def _pairs(tmp_path: Path, container_predictions: pd.DataFrame | None = None) -> tuple[tuple[Path, Path], tuple[Path, Path]]:
    reference_dir, container_dir = tmp_path / "reference", tmp_path / "container"
    reference_dir.mkdir(); container_dir.mkdir()
    return _write_pair(reference_dir, _prediction_frame(), _eligibility_frame()), _write_pair(container_dir, container_predictions if container_predictions is not None else _prediction_frame(), _eligibility_frame())

def test_dockerfile_static_contract() -> None:
    content = (ROOT / "Dockerfile.ml-inference").read_text(encoding="utf-8")
    lower = content.lower()
    assert "from python:3.12-slim" in lower and "user inference" in lower
    entrypoint = next(line for line in content.splitlines() if line.startswith("ENTRYPOINT "))
    assert "scripts/run_neural_survival_batch_local.py" in entrypoint and '"/input/discharge_cycles_health.parquet"' in entrypoint
    assert not any(line.startswith("CMD ") for line in content.splitlines())
    assert all(forbidden not in lower for forbidden in ("copy data/", "copy models/", "copy pipeline/ml/calibrate_neural_survival.py", "aws_access_key", "aws_secret"))

def test_dockerfile_includes_transitive_local_imports() -> None:
    content = (ROOT / "Dockerfile.ml-inference").read_text(encoding="utf-8")
    copied_sources = {parts[1] for line in content.splitlines() if line.startswith("COPY ") for parts in [line.split()]}
    missing = set()
    for source in copied_sources:
        if source.endswith(".py"):
            for node in ast.walk(ast.parse((ROOT / source).read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pipeline."):
                    dependency = node.module.replace(".", "/") + ".py"
                    if dependency not in copied_sources: missing.add(dependency)
    assert not missing

def test_inference_requirements_are_pinned_and_cpu_only() -> None:
    content = (ROOT / "requirements-ml-inference.txt").read_text(encoding="utf-8")
    packages = [line.strip() for line in content.splitlines() if line.strip() and not line.startswith(("#", "--"))]
    assert packages and all("==" in line for line in packages)
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in content and "torch==2.13.0+cpu" in content
    assert all(name not in content.lower() for name in ("streamlit", "plotly", "matplotlib", "boto3"))

def test_dockerignore_excludes_runtime_artifacts_and_caches() -> None:
    entries = set((ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines())
    assert {"data/", "models/", ".venv/", ".git/", ".env", "*.parquet", "*.pt", "*.pth", "*.joblib", ".pytest_cache/", ".mypy_cache/", ".ruff_cache/", ".coverage", "htmlcov/"}.issubset(entries)

def test_documentation_states_docker_permission_and_security_prerequisites() -> None:
    content = (ROOT / "docs/ml_neural_survival_docker.md").read_text(encoding="utf-8").lower()
    assert "sudo docker" in content and "docker's group" in content and "root-equivalent" in content and "permission denied" in content

def test_verifier_summary_reports_exact_numeric_equality(tmp_path: Path) -> None:
    verifier = _load_verifier_module(); reference, container = _pairs(tmp_path)
    summary = verifier.verify_outputs(*reference, *container)
    assert (summary.prediction_row_count, summary.eligibility_row_count) == (1, 1)
    assert summary.keys_and_categorical_values_exact and summary.maximum_absolute_numeric_difference == 0.0 and summary.every_numeric_value_exact

def test_verifier_summary_reports_in_tolerance_numeric_difference_and_column(tmp_path: Path) -> None:
    verifier = _load_verifier_module(); changed = _prediction_frame()
    changed.loc[0, "expected_rul_model_std"] = 0.20000002
    reference, container = _pairs(tmp_path, changed)
    summary = verifier.verify_outputs(*reference, *container)
    assert summary.maximum_absolute_numeric_difference == pytest.approx(2e-8)
    assert summary.maximum_difference_column == "expected_rul_model_std" and not summary.every_numeric_value_exact

def test_verifier_summary_includes_manifest_sha(tmp_path: Path) -> None:
    verifier = _load_verifier_module(); reference, container = _pairs(tmp_path)
    manifest = tmp_path / "manifest.json"; manifest.write_text('{"bundle": "frozen"}\n', encoding="utf-8")
    summary = verifier.verify_outputs(*reference, *container, reference_bundle_manifest=manifest, container_bundle_manifest=manifest)
    assert summary.manifest_sha256 == verifier._sha256(manifest)

def test_verifier_rejects_missing_prediction_keys(tmp_path: Path) -> None:
    verifier = _load_verifier_module(); reference, container = _pairs(tmp_path, _prediction_frame().drop(columns=["prediction_cycle"]))
    with pytest.raises(verifier.VerificationError, match="required columns"): verifier.verify_outputs(*reference, *container)

def test_verifier_rejects_duplicate_prediction_keys(tmp_path: Path) -> None:
    verifier = _load_verifier_module(); reference, container = _pairs(tmp_path, pd.concat([_prediction_frame(), _prediction_frame()], ignore_index=True))
    with pytest.raises(verifier.VerificationError, match="duplicate"): verifier.verify_outputs(*reference, *container)

def test_verifier_rejects_numerical_drift_outside_tolerance(tmp_path: Path) -> None:
    verifier = _load_verifier_module(); reference, container = _pairs(tmp_path, _prediction_frame(13.0))
    with pytest.raises(verifier.VerificationError, match="numeric column"): verifier.verify_outputs(*reference, *container)
