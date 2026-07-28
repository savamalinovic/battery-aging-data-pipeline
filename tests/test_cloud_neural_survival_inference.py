from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import pipeline.ml.cloud_neural_survival_inference as cloud
from pipeline.ml.batch_neural_survival_inference import BatchInferenceSummary
import scripts.run_neural_survival_batch_cloud as cloud_cli


class FakeS3:
    def __init__(self, objects=None):
        self.objects = dict(objects or {})
        self.calls = []
        self.get_requests = []
        self.fail_put_key = None
        self.fail_head_key = None
        self.conditional_conflict = False
        self.mutate_on_get = None
        self.response_overrides = {}

    def _record(self, key):
        value = self.objects[key]
        if not isinstance(value, dict):
            value = {"body": value}
        body = value["body"]
        return {
            "body": body,
            "metadata": value.get("metadata", {}),
            "etag": value.get("etag", f'"{hashlib.md5(body).hexdigest()}"'),
            "version_id": value.get("version_id", "v1"),
            "content_length": value.get("content_length", len(body)),
            "content_type": value.get("content_type"),
        }

    @staticmethod
    def _precondition():
        error = RuntimeError("conditional conflict")
        error.response = {"Error": {"Code": "PreconditionFailed"}}
        return error

    def head_object(self, *, Bucket, Key):
        self.calls.append(("head", Key))
        if Key == self.fail_head_key:
            raise OSError("head failed")
        if Key not in self.objects:
            raise KeyError(Key)
        record = self._record(Key)
        return {"ETag": record["etag"], "VersionId": record["version_id"], "ContentLength": record["content_length"], "Metadata": record["metadata"]}

    def get_object(self, *, Bucket, Key, **kwargs):
        self.calls.append(("get", Key))
        self.get_requests.append({"Key": Key, **kwargs})
        if Key not in self.objects:
            raise KeyError(Key)
        if self.mutate_on_get == Key:
            self.objects[Key] = {"body": b"changed", "version_id": "v2"}
            self.mutate_on_get = None
        record = self._record(Key)
        if kwargs.get("VersionId") is not None and kwargs["VersionId"] != record["version_id"]:
            raise self._precondition()
        if kwargs.get("IfMatch") is not None and kwargs["IfMatch"] != record["etag"]:
            raise self._precondition()
        response = {"Body": io.BytesIO(record["body"]), "ETag": record["etag"], "VersionId": record["version_id"], "ContentLength": record["content_length"], "Metadata": record["metadata"]}
        response.update(self.response_overrides.get(Key, {}))
        return response

    def put_object(self, **kwargs):
        key = kwargs["Key"]
        self.calls.append(("put", key))
        if key == self.fail_put_key:
            raise OSError("put failed")
        if kwargs.get("IfNoneMatch") == "*" and (self.conditional_conflict or key in self.objects):
            raise self._precondition()
        body = kwargs["Body"]
        self.objects[key] = {
            "body": body.read() if hasattr(body, "read") else body,
            "metadata": kwargs.get("Metadata", {}),
            "content_type": kwargs.get("ContentType"),
            "version_id": "v1",
        }


def env(**updates):
    values = {
        "AWS_REGION": "eu-central-1", "S3_BUCKET": "unit-bucket",
        "S3_ML_HEALTH_KEY": "output/health.parquet", "S3_ML_METADATA_KEY": "ml/metadata.csv",
        "S3_ML_BUNDLE_PREFIX": "models/neural-survival/abc123/",
        "S3_ML_BUNDLE_MANIFEST_SHA256": "a" * 64,
        "S3_ML_OUTPUT_PREFIX": "output/ml/runs/", "ML_INFERENCE_RUN_ID": "run-42",
        "ML_INCLUDE_CALIBRATED_WARNING": "false",
    }
    values.update(updates)
    return values


def config(**updates):
    return cloud.cloud_inference_config_from_env(env(**updates))


def test_configuration_contract_rejects_missing_hash_blank_sha_unsafe_run_and_latest_prefix():
    parsed = config(S3_ML_OUTPUT_PREFIX="output/ml/runs")
    assert parsed.output_root_prefix == "output/ml/runs/"
    assert parsed.output_prefix.endswith("run-42/")
    for update, pattern in [
        ({"S3_BUCKET": ""}, "S3_BUCKET"),
        ({"S3_ML_BUNDLE_MANIFEST_SHA256": "not-a-hash"}, "SHA-256"),
        ({"ML_INFERENCE_RUN_ID": "../unsafe"}, "unsafe"),
        ({"S3_ML_BUNDLE_PREFIX": "models/neural-survival/latest/"}, "latest"),
    ]:
        with pytest.raises(cloud.CloudConfigurationError, match=pattern):
            config(**update)


def test_bundle_download_checks_manifest_before_children_and_preserves_relative_paths(monkeypatch, tmp_path):
    manifest = json.loads((Path("models/neural_survival_inference_bundle") / "manifest.json").read_text())
    raw = json.dumps(manifest).encode()
    declared = cloud._bundle_artifacts(manifest)
    s3 = FakeS3({"models/neural-survival/abc123/manifest.json": raw, **{f"models/neural-survival/abc123/{key}": b"artifact" for key, _ in declared}})
    monkeypatch.setattr(cloud, "load_neural_survival_bundle", lambda path: path)
    provenance, count = cloud._download_bundle(s3, config(S3_ML_BUNDLE_MANIFEST_SHA256=hashlib.sha256(raw).hexdigest()), tmp_path / "bundle")
    assert count == 20 and provenance.sha256 == hashlib.sha256(raw).hexdigest()
    downloads = [key for op, key in s3.calls if op == "get"]
    assert downloads[0].endswith("manifest.json")
    assert (tmp_path / "bundle" / "fold_1" / manifest["folds"][0]["checkpoint_filename"]).is_file()
    assert len(downloads) == 21
    assert all(request.get("VersionId") == "v1" for request in s3.get_requests)


def test_manifest_hash_mismatch_stops_before_children_or_loader(monkeypatch, tmp_path):
    s3 = FakeS3({"models/neural-survival/abc123/manifest.json": b"{}"})
    loader_paths = []
    monkeypatch.setattr(cloud, "load_neural_survival_bundle", loader_paths.append)
    with pytest.raises(cloud.CloudIntegrityError, match="SHA-256"):
        cloud._download_bundle(s3, config(), tmp_path / "bundle")
    assert [key for op, key in s3.calls if op == "get"] == ["models/neural-survival/abc123/manifest.json"]
    assert not loader_paths


def test_traversal_and_duplicate_bundle_destinations_are_rejected():
    manifest = {"folds": [{"fold_number": 1, "checkpoint_filename": "../bad", "preprocessor_filename": "p", "model_metadata_filename": "m", "preprocessing_metadata_filename": "x"}]}
    with pytest.raises(cloud.CloudIntegrityError, match="unsafe"):
        cloud._bundle_artifacts(manifest)
    manifest["folds"][0]["checkpoint_filename"] = "same"
    manifest["folds"][0]["preprocessor_filename"] = "same"
    with pytest.raises(cloud.CloudIntegrityError, match="duplicate"):
        cloud._bundle_artifacts(manifest)


def test_snapshot_download_uses_version_id_and_detects_object_change(tmp_path):
    s3 = FakeS3({"output/health.parquet": {"body": b"stable", "version_id": "v7"}})
    downloaded = cloud._download(s3, config(), "output/health.parquet", tmp_path / "health.parquet")
    assert downloaded.version_id == "v7"
    assert s3.get_requests[-1]["VersionId"] == "v7"
    s3.mutate_on_get = "output/health.parquet"
    with pytest.raises(cloud.CloudIntegrityError, match="changed"):
        cloud._download(s3, config(), "output/health.parquet", tmp_path / "changed.parquet")


def test_snapshot_download_uses_etag_ifmatch_without_version_and_checks_response_identity(tmp_path):
    s3 = FakeS3({"ml/metadata.csv": {"body": b"metadata", "version_id": None}})
    cloud._download(s3, config(), "ml/metadata.csv", tmp_path / "metadata.csv")
    assert s3.get_requests[-1]["IfMatch"] == s3.head_object(Bucket="unit-bucket", Key="ml/metadata.csv")["ETag"]
    s3.response_overrides["ml/metadata.csv"] = {"ETag": '"wrong"'}
    with pytest.raises(cloud.CloudIntegrityError, match="ETag"):
        cloud._download(s3, config(), "ml/metadata.csv", tmp_path / "wrong.csv")


@pytest.mark.parametrize("override, pattern", [
    ({"content_length": 99}, "byte count"),
    ({"response": {"VersionId": "v-other"}}, "VersionId"),
])
def test_snapshot_download_rejects_length_and_returned_identity_mismatches(tmp_path, override, pattern):
    value = {"body": b"health", "version_id": "v1"}
    if "content_length" in override:
        value["content_length"] = override["content_length"]
    s3 = FakeS3({"output/health.parquet": value})
    if "response" in override:
        s3.response_overrides["output/health.parquet"] = override["response"]
    with pytest.raises(cloud.CloudIntegrityError, match=pattern):
        cloud._download(s3, config(), "output/health.parquet", tmp_path / "health.parquet")


def fake_batch(*, health_path, metadata_path, bundle_directory, output_path, eligibility_output_path, **kwargs):
    assert kwargs["mode"] == "latest" and kwargs["overwrite"] is False
    pd.DataFrame({"battery_id": ["B1"], "prediction_cycle": [5]}).to_parquet(output_path, index=False)
    pd.DataFrame({"battery_id": ["B1", "B2"], "status": ["eligible", "metadata_without_health_rows"]}).to_parquet(eligibility_output_path, index=False)
    return BatchInferenceSummary(2, 1, 1, 1, "latest", kwargs["include_calibrated_warning"], output_path, eligibility_output_path, "a" * 64)


def prepared_run(monkeypatch):
    monkeypatch.setattr(cloud, "_download_bundle", lambda *args: (cloud.ObjectProvenance("models/neural-survival/abc123/manifest.json", '"m"', "v1", 2, "a" * 64), 20))
    monkeypatch.setattr(cloud, "run_batch_neural_survival_inference", fake_batch)
    return FakeS3({"output/health.parquet": b"health", "ml/metadata.csv": b"metadata"})


def completed_run(monkeypatch):
    s3 = prepared_run(monkeypatch)
    result = cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3)
    monkeypatch.setattr(cloud, "run_batch_neural_survival_inference", lambda **_: pytest.fail("completed runs must not rerun"))
    return s3, result


def rewrite_success(s3, result, **updates):
    value = json.loads(s3.objects[result.success_key]["body"])
    value.update(updates)
    s3.objects[result.success_key]["body"] = cloud._json_bytes(value)


def test_run_uploads_parquets_verifies_them_and_writes_deterministic_success_last(monkeypatch):
    s3 = prepared_run(monkeypatch)
    result = cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3)
    assert result.status == "completed" and result.downloaded_bundle_artifact_count == 20
    puts = [key for op, key in s3.calls if op == "put"]
    assert puts == [result.prediction_key, result.eligibility_key, result.success_key]
    assert s3.objects[result.prediction_key]["metadata"]["sha256"]
    assert s3.objects[result.prediction_key]["content_type"] == "application/vnd.apache.parquet"
    assert s3.objects[result.eligibility_key]["content_type"] == "application/vnd.apache.parquet"
    assert s3.objects[result.success_key]["content_type"] == "application/json"
    success = json.loads(s3.objects[result.success_key]["body"])
    assert success["schema_version"] == "1.0.0"
    assert success["prediction_source"] == "five_fold_ensemble_batch_inference"
    assert cloud._json_bytes(success) == cloud._json_bytes(json.loads(cloud._json_bytes(success)))


@pytest.mark.parametrize("failure", ["prediction", "eligibility", "head"])
def test_upload_or_verification_failure_never_writes_success(monkeypatch, failure):
    s3 = prepared_run(monkeypatch)
    output_prefix = config().output_prefix
    if failure == "prediction":
        s3.fail_put_key = f"{output_prefix}{cloud.PREDICTIONS_FILENAME}"
    elif failure == "eligibility":
        s3.fail_put_key = f"{output_prefix}{cloud.ELIGIBILITY_FILENAME}"
    else:
        s3.fail_head_key = f"{output_prefix}{cloud.PREDICTIONS_FILENAME}"
    with pytest.raises(OSError):
        cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3)
    assert f"{output_prefix}{cloud.SUCCESS_FILENAME}" not in s3.objects


def test_completed_matching_run_is_idempotent_and_conflicting_run_fails(monkeypatch):
    s3, completed = completed_run(monkeypatch)
    assert cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3).status == "already_complete"
    with pytest.raises(cloud.CloudIntegrityError, match="include_calibrated_warning"):
        cloud.run_cloud_neural_survival_inference(config=config(ML_INCLUDE_CALIBRATED_WARNING="true"), s3_client=s3)
    assert completed.success_key in s3.objects


@pytest.mark.parametrize("label", ["prediction", "eligibility"])
def test_completed_run_with_missing_output_fails_without_rerun(monkeypatch, label):
    s3, result = completed_run(monkeypatch)
    del s3.objects[result.prediction_key if label == "prediction" else result.eligibility_key]
    with pytest.raises(cloud.CloudIntegrityError, match="missing"):
        cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3)


@pytest.mark.parametrize("mutation", ["replaced_body", "wrong_sha", "wrong_length", "wrong_run_id"])
def test_completed_run_rejects_corrupt_or_stale_output(monkeypatch, mutation):
    s3, result = completed_run(monkeypatch)
    if mutation == "replaced_body":
        s3.objects[result.prediction_key]["body"] = b"replacement"
    elif mutation == "wrong_sha":
        rewrite_success(s3, result, prediction_sha256="0" * 64)
    elif mutation == "wrong_length":
        rewrite_success(s3, result, prediction_content_length=1)
    else:
        s3.objects[result.prediction_key]["metadata"]["run-id"] = "other-run"
    with pytest.raises(cloud.CloudIntegrityError):
        cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3)


@pytest.mark.parametrize("update", [
    {"prediction_key": "output/ml/runs/other/neural_survival_batch_predictions.parquet"},
    {"bundle_prefix": "models/neural-survival/other/"},
    {"aws_region": "us-east-1"},
])
def test_completed_run_rejects_success_manifest_outside_active_configuration(monkeypatch, update):
    s3, result = completed_run(monkeypatch)
    rewrite_success(s3, result, **update)
    with pytest.raises(cloud.CloudIntegrityError, match="active configuration"):
        cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3)


def test_partial_run_without_success_marker_is_retried(monkeypatch):
    s3 = prepared_run(monkeypatch)
    partial_key = f"{config().output_prefix}{cloud.PREDICTIONS_FILENAME}"
    s3.objects[partial_key] = {"body": b"old partial", "metadata": {"sha256": "stale", "run-id": "run-42"}}
    assert cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3).status == "completed"


def test_temporary_workspace_is_cleaned_after_success_and_failure(monkeypatch, tmp_path):
    paths = []

    class TrackingTemporaryDirectory:
        def __init__(self, *args, **kwargs):
            self.path = tmp_path / f"workspace-{len(paths)}"
            self.path.mkdir()
            paths.append(self.path)

        def __enter__(self):
            return str(self.path)

        def __exit__(self, *args):
            shutil.rmtree(self.path)

    monkeypatch.setattr(cloud.tempfile, "TemporaryDirectory", TrackingTemporaryDirectory)
    s3 = prepared_run(monkeypatch)
    cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3)
    monkeypatch.setattr(cloud, "_download_bundle", lambda *args: (_ for _ in ()).throw(cloud.CloudIntegrityError("download failed")))
    with pytest.raises(cloud.CloudIntegrityError, match="download failed"):
        cloud.run_cloud_neural_survival_inference(config=config(ML_INFERENCE_RUN_ID="run-fail"), s3_client=s3)
    assert paths and all(not path.exists() for path in paths)


@pytest.mark.parametrize("result_status", ["completed", "already_complete"])
def test_cli_returns_zero_for_completed_states(monkeypatch, capsys, result_status):
    expected = cloud.CloudInferenceResult(result_status, "run-42", "prediction", "eligibility", "success", 1, 2, 20)
    monkeypatch.setattr(cloud_cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cloud_cli, "cloud_inference_config_from_env", config)
    monkeypatch.setattr(cloud_cli, "get_s3_client", lambda region: object())
    monkeypatch.setattr(cloud_cli, "run_cloud_neural_survival_inference", lambda **_: expected)
    assert cloud_cli.main() == 0
    assert result_status in capsys.readouterr().out


@pytest.mark.parametrize("error", [cloud.CloudConfigurationError("bad config"), cloud.CloudIntegrityError("bad bytes"), OSError("publish failed")])
def test_cli_returns_nonzero_for_config_integrity_and_publication_errors(monkeypatch, capsys, error):
    monkeypatch.setattr(cloud_cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cloud_cli, "cloud_inference_config_from_env", config)
    monkeypatch.setattr(cloud_cli, "get_s3_client", lambda region: object())
    monkeypatch.setattr(cloud_cli, "run_cloud_neural_survival_inference", lambda **_: (_ for _ in ()).throw(error))
    assert cloud_cli.main() == 2
    assert str(error) in capsys.readouterr().err


def test_conditional_success_conflict_is_explicit(monkeypatch):
    s3 = prepared_run(monkeypatch)
    s3.conditional_conflict = True
    with pytest.raises(cloud.ConcurrentPublicationError):
        cloud.run_cloud_neural_survival_inference(config=config(), s3_client=s3)
