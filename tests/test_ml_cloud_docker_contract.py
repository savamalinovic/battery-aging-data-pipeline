"""Offline/static contract tests for the standalone cloud inference image."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _copied_sources(dockerfile: Path) -> set[str]:
    sources: set[str] = set()
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        if line.startswith("COPY "):
            parts = line.split()
            sources.update(parts[1:-1])
    return sources


def test_cloud_dockerfile_is_a_cpu_only_nonroot_cloud_entrypoint() -> None:
    content = (ROOT / "Dockerfile.ml-cloud").read_text(encoding="utf-8")
    lower = content.lower()
    assert "from python:3.12-slim" in lower
    assert "user 10001:10001" in lower
    assert 'ENTRYPOINT ["python", "scripts/run_neural_survival_batch_cloud.py"]' in content
    assert "torch==" not in lower  # torch is pinned once in the inference base requirements.
    assert not any(forbidden in lower for forbidden in (
        "copy data/", "copy models/", "copy tests/", "copy docs/", "copy dashboard/",
        "copy pipeline/ml/train_", "copy pipeline/ml/search_", "aws_access_key", "aws_secret",
    ))


def test_cloud_runtime_is_the_local_runtime_plus_reviewed_cloud_sources() -> None:
    local = _copied_sources(ROOT / "Dockerfile.ml-inference")
    cloud = _copied_sources(ROOT / "Dockerfile.ml-cloud")
    required = {source for source in local if source.endswith(".py")}
    # The two entrypoint scripts are equivalent runtime roles; the cloud image
    # deliberately must not ship the mount-oriented local CLI.
    assert required.difference({"scripts/run_neural_survival_batch_local.py"}).issubset(cloud)
    assert "scripts/run_neural_survival_batch_cloud.py" in cloud
    cloud_python = {source for source in cloud if source.endswith(".py")}
    assert cloud_python.difference(required) == {
        "pipeline/s3_io.py",
        "pipeline/ml/cloud_neural_survival_inference.py",
        "scripts/run_neural_survival_batch_cloud.py",
    }


def test_cloud_requirements_are_pinned_strict_inference_superset() -> None:
    content = (ROOT / "requirements-ml-cloud.txt").read_text(encoding="utf-8")
    assert "-r requirements-ml-inference.txt" in content
    packages = [line.strip() for line in content.splitlines() if line.strip() and not line.startswith(("#", "-"))]
    assert packages and all("==" in package for package in packages)
    for package in ("boto3", "botocore", "s3transfer", "jmespath", "python-dateutil", "urllib3", "six", "python-dotenv"):
        assert any(line.startswith(package + "==") for line in packages)
    assert all(name not in content.lower() for name in ("streamlit", "plotly", "matplotlib", "awscli", "jupyter", "pytest", "moto", "localstack"))


def test_cloud_copies_cover_transitive_pipeline_imports() -> None:
    copied = _copied_sources(ROOT / "Dockerfile.ml-cloud")
    missing: set[str] = set()
    for source in copied:
        if not source.endswith(".py"):
            continue
        for node in ast.walk(ast.parse((ROOT / source).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pipeline."):
                dependency = node.module.replace(".", "/") + ".py"
                # The inference Dockerfile deliberately maps this legacy module
                # to its historical import name for joblib compatibility.
                if dependency == "pipeline/ml/protocol_preprocessor_runtime.py":
                    dependency = "pipeline/ml/protocol_preprocessor_runtime.py"
                if dependency not in copied:
                    missing.add(dependency)
    assert not missing


def test_get_s3_client_endpoint_override_is_backward_compatible(monkeypatch) -> None:
    import pipeline.s3_io as s3_io
    calls = []
    monkeypatch.setattr(s3_io.boto3, "client", lambda *args, **kwargs: calls.append((args, kwargs)) or object())
    s3_io.get_s3_client("eu-central-1")
    s3_io.get_s3_client("eu-central-1", endpoint_url="http://localhost:4566")
    assert calls == [
        (("s3",), {"region_name": "eu-central-1"}),
        (("s3",), {"region_name": "eu-central-1", "endpoint_url": "http://localhost:4566"}),
    ]


def test_cloud_cli_passes_endpoint_only_when_configured(monkeypatch) -> None:
    cli = _module(ROOT / "scripts/run_neural_survival_batch_cloud.py", "cloud_cli_endpoint_contract")
    config = type("Config", (), {"aws_region": "eu-central-1"})()
    calls = []
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "cloud_inference_config_from_env", lambda: config)
    monkeypatch.setattr(cli, "get_s3_client", lambda *args, **kwargs: calls.append((args, kwargs)) or object())
    monkeypatch.setattr(cli, "run_cloud_neural_survival_inference", lambda **_: type("R", (), {"status": "completed", "run_id": "r", "prediction_key": "p", "eligibility_key": "e", "success_key": "s", "prediction_row_count": 1, "eligibility_row_count": 1, "downloaded_bundle_artifact_count": 20})())
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
    assert cli.main() == 0
    assert calls[-1] == (("eu-central-1",), {})
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "http://localhost:4566")
    assert cli.main() == 0
    assert calls[-1] == (("eu-central-1",), {"endpoint_url": "http://localhost:4566"})


class _FakeSeederS3:
    def __init__(self):
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}
        self.versioning = None

    def create_bucket(self, **kwargs):
        self.created = kwargs

    def put_bucket_versioning(self, *, Bucket, VersioningConfiguration):
        self.versioning = VersioningConfiguration["Status"]

    def get_bucket_versioning(self, *, Bucket):
        return {"Status": self.versioning}

    def put_object(self, *, Bucket, Key, Body, Metadata):
        self.objects[Key] = (Body.read() if hasattr(Body, "read") else Body, Metadata)

    def head_object(self, *, Bucket, Key):
        body, metadata = self.objects[Key]
        return {"Metadata": metadata, "ContentLength": len(body), "VersionId": "v1", "ETag": '"etag"'}

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key][0])}


def _copy_bundle(tmp_path: Path) -> Path:
    source = ROOT / "models/neural_survival_inference_bundle"
    target = tmp_path / "bundle"
    for path in source.rglob("*"):
        if path.is_file():
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(path.read_bytes())
    return target


def test_seeder_endpoint_and_bundle_safety_offline(tmp_path: Path) -> None:
    seed = _module(ROOT / "scripts/seed_neural_survival_localstack.py", "localstack_seed_contract")
    for value in (None, "", "https://s3.eu-central-1.amazonaws.com"):
        with pytest.raises(seed.LocalstackSeedError):
            seed.require_local_endpoint(value)
    assert seed.require_local_endpoint("http://localhost:4566") == "http://localhost:4566"
    assert seed.require_local_endpoint("http://localstack:4566") == "http://localstack:4566"
    bundle = _copy_bundle(tmp_path)
    client = _FakeSeederS3()
    health, metadata = tmp_path / "health.parquet", tmp_path / "metadata.csv"
    health.write_bytes(b"health"); metadata.write_text("battery_id\nB1\n", encoding="utf-8")
    summary = seed.seed_localstack(endpoint_url="http://localhost:4566", bucket="local-test", region_name="eu-central-1", health_path=health, metadata_path=metadata, bundle_directory=bundle, s3_client=client)
    assert summary["artifact_count"] == 20 and summary["versioning_status"] == "Enabled"
    assert len(client.objects) == 23
    assert hashlib.sha256(client.objects["models/neural-survival/frozen-v1/manifest.json"][0]).hexdigest() == summary["manifest_sha256"]
    (bundle / "extra.txt").write_text("no", encoding="utf-8")
    with pytest.raises(seed.LocalstackSeedError, match="undeclared"):
        seed._bundle_uploads(bundle, "models/neural-survival/frozen-v1/")


def test_seeder_rejects_traversal_and_latest_prefix_offline(tmp_path: Path) -> None:
    seed = _module(ROOT / "scripts/seed_neural_survival_localstack.py", "localstack_seed_traversal_contract")
    with pytest.raises(seed.LocalstackSeedError, match="safe"):
        seed._safe_key("../input", "input")
    with pytest.raises(seed.LocalstackSeedError, match="latest"):
        seed._normal_prefix("models/latest/")


def test_integration_verifier_import_has_no_network_actions_and_rejects_real_endpoint() -> None:
    verifier = _module(ROOT / "scripts/verify_neural_survival_cloud_container.py", "cloud_container_verifier_contract")
    with pytest.raises(verifier.CloudContainerVerificationError, match="non-local"):
        verifier.verify_cloud_container(endpoint_url="https://s3.amazonaws.com", bucket="local-test", run_id="safe-run", build_image=False)
