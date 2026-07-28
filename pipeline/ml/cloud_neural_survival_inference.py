"""Production-safe S3 wrapper for frozen neural-survival batch inference.

This module deliberately contains no feature engineering or model inference.
It stages verified inputs and delegates those responsibilities to the reviewed
local batch inference entry point.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import pandas as pd

from pipeline.ml.batch_neural_survival_inference import (
    EVALUATION_NOTICE,
    PREDICTION_SOURCE,
    BatchInferenceSummary,
    run_batch_neural_survival_inference,
)
from pipeline.ml.build_neural_survival_bundle import MAXIMUM_HORIZON, PRIMARY_INFERENCE_POLICY
from pipeline.ml.neural_survival_inference import (
    load_neural_survival_bundle,
    validate_neural_survival_bundle_manifest,
)


SUCCESS_SCHEMA_VERSION = "1.0.0"
SUCCESS_FILENAME = "_SUCCESS.json"
PREDICTIONS_FILENAME = "neural_survival_batch_predictions.parquet"
ELIGIBILITY_FILENAME = "neural_survival_batch_eligibility.parquet"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class CloudInferenceError(RuntimeError):
    """Base error for the cloud inference wrapper."""


class CloudConfigurationError(CloudInferenceError):
    """Raised for invalid cloud inference configuration."""


class CloudIntegrityError(CloudInferenceError):
    """Raised when a downloaded or uploaded object fails verification."""


class CompletedRunConflictError(CloudInferenceError):
    """Raised when a completed run ID is reused with different inputs."""


class ConcurrentPublicationError(CloudInferenceError):
    """Raised when another worker publishes the completion marker first."""


@dataclass(frozen=True)
class CloudInferenceConfig:
    aws_region: str
    bucket: str
    health_key: str
    metadata_key: str
    bundle_prefix: str
    expected_bundle_manifest_sha256: str
    output_root_prefix: str
    run_id: str
    include_calibrated_warning: bool

    @property
    def output_prefix(self) -> str:
        return f"{self.output_root_prefix}{self.run_id}/"


@dataclass(frozen=True)
class ObjectProvenance:
    s3_key: str
    etag: str | None
    version_id: str | None
    content_length: int | None
    sha256: str


@dataclass(frozen=True)
class CloudInferenceResult:
    status: str
    run_id: str
    prediction_key: str
    eligibility_key: str
    success_key: str
    prediction_row_count: int | None
    eligibility_row_count: int | None
    downloaded_bundle_artifact_count: int


def _required(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name)
    if value is None or not value.strip():
        raise CloudConfigurationError(f"missing required environment variable: {name}")
    return value.strip()


def _normal_key(value: str, name: str) -> str:
    value = value.strip()
    if not value or value.startswith("/") or "\\" in value:
        raise CloudConfigurationError(f"{name} must be a non-blank relative S3 key")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise CloudConfigurationError(f"{name} contains an unsafe S3 key path")
    return value


def _normal_prefix(value: str, name: str) -> str:
    key = _normal_key(value.rstrip("/"), name)
    return f"{key}/"


def _boolean(environment: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = environment.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise CloudConfigurationError(f"{name} must be true or false")


def cloud_inference_config_from_env(environment: Mapping[str, str] | None = None) -> CloudInferenceConfig:
    """Parse the explicit, non-secret cloud inference environment contract."""
    source = os.environ if environment is None else environment
    if "AWS_REGION" in source and not str(source["AWS_REGION"]).strip():
        raise CloudConfigurationError("AWS_REGION must not be blank")
    aws_region = str(source.get("AWS_REGION", "eu-central-1")).strip()
    bucket = _required(source, "S3_BUCKET")
    health_key = _normal_key(_required(source, "S3_ML_HEALTH_KEY"), "S3_ML_HEALTH_KEY")
    metadata_key = _normal_key(_required(source, "S3_ML_METADATA_KEY"), "S3_ML_METADATA_KEY")
    bundle_prefix = _normal_prefix(_required(source, "S3_ML_BUNDLE_PREFIX"), "S3_ML_BUNDLE_PREFIX")
    if bundle_prefix.rstrip("/").split("/")[-1].lower() == "latest":
        raise CloudConfigurationError("S3_ML_BUNDLE_PREFIX must name an immutable version, not latest")
    expected_hash = _required(source, "S3_ML_BUNDLE_MANIFEST_SHA256").lower()
    if not _SHA256_RE.fullmatch(expected_hash):
        raise CloudConfigurationError("S3_ML_BUNDLE_MANIFEST_SHA256 must be a lowercase SHA-256 hex digest")
    output_root_prefix = _normal_prefix(_required(source, "S3_ML_OUTPUT_PREFIX"), "S3_ML_OUTPUT_PREFIX")
    run_id = _required(source, "ML_INFERENCE_RUN_ID")
    if not _RUN_ID_RE.fullmatch(run_id):
        raise CloudConfigurationError("ML_INFERENCE_RUN_ID contains unsafe characters")
    return CloudInferenceConfig(
        aws_region=aws_region,
        bucket=bucket,
        health_key=health_key,
        metadata_key=metadata_key,
        bundle_prefix=bundle_prefix,
        expected_bundle_manifest_sha256=expected_hash,
        output_root_prefix=output_root_prefix,
        run_id=run_id,
        include_calibrated_warning=_boolean(source, "ML_INCLUDE_CALIBRATED_WARNING"),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_not_found(exc: Exception) -> bool:
    if isinstance(exc, (KeyError, FileNotFoundError)):
        return True
    response = getattr(exc, "response", None)
    code = str(response.get("Error", {}).get("Code", "")) if isinstance(response, dict) else ""
    return code in {"404", "NoSuchKey", "NotFound", "NoSuchBucket"}


def _is_precondition_failed(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    code = str(response.get("Error", {}).get("Code", "")) if isinstance(response, dict) else ""
    return code in {"PreconditionFailed", "412", "ConditionalRequestConflict"}


def _head(client: Any, config: CloudInferenceConfig, key: str) -> dict[str, Any]:
    result = client.head_object(Bucket=config.bucket, Key=key)
    if not isinstance(result, dict):
        raise CloudIntegrityError(f"head_object returned an invalid response for {key}")
    return result


def _head_identity(head: Mapping[str, Any]) -> dict[str, str | None]:
    return {"etag": head.get("ETag"), "version_id": head.get("VersionId")}


def _snapshot_stream(
    client: Any,
    config: CloudInferenceConfig,
    key: str,
    write_chunk: Any,
) -> tuple[ObjectProvenance, dict[str, str]]:
    """Read one immutable S3 object snapshot and stream it to ``write_chunk``."""
    head = _head(client, config, key)
    identity = _head_identity(head)
    expected_length = head.get("ContentLength")
    if not isinstance(expected_length, int) or expected_length < 0:
        raise CloudIntegrityError(f"head_object returned an invalid ContentLength for {key}")
    request: dict[str, Any] = {"Bucket": config.bucket, "Key": key}
    if identity["version_id"] is not None:
        request["VersionId"] = identity["version_id"]
    elif identity["etag"]:
        request["IfMatch"] = identity["etag"]
    else:
        raise CloudIntegrityError(f"S3 object has neither VersionId nor ETag for conditional download: {key}")
    try:
        response = client.get_object(**request)
    except Exception as exc:
        if _is_precondition_failed(exc) or _is_not_found(exc):
            raise CloudIntegrityError(f"S3 object changed before snapshot download: {key}") from exc
        raise
    if not isinstance(response, dict):
        raise CloudIntegrityError(f"get_object returned an invalid response for {key}")
    returned_version = response.get("VersionId")
    returned_etag = response.get("ETag")
    returned_length = response.get("ContentLength")
    if identity["version_id"] is not None and returned_version != identity["version_id"]:
        raise CloudIntegrityError(f"S3 VersionId changed during snapshot download: {key}")
    if not isinstance(returned_etag, str) or returned_etag != identity["etag"]:
        raise CloudIntegrityError(f"S3 ETag changed during snapshot download: {key}")
    if returned_length != expected_length:
        raise CloudIntegrityError(f"S3 ContentLength changed during snapshot download: {key}")
    body = response.get("Body")
    if not hasattr(body, "read"):
        raise CloudIntegrityError(f"get_object response is missing a streaming body for {key}")
    digest = hashlib.sha256()
    byte_count = 0
    try:
        while True:
            chunk = body.read(1024 * 1024)
            if not chunk:
                break
            if not isinstance(chunk, bytes):
                raise CloudIntegrityError(f"S3 response body returned non-bytes for {key}")
            write_chunk(chunk)
            digest.update(chunk)
            byte_count += len(chunk)
    finally:
        close = getattr(body, "close", None)
        if callable(close):
            close()
    if byte_count != expected_length:
        raise CloudIntegrityError(f"downloaded byte count does not match ContentLength for {key}")
    metadata = {str(name).lower(): str(value) for name, value in dict(response.get("Metadata", {})).items()}
    return ObjectProvenance(
        s3_key=key,
        etag=returned_etag,
        version_id=returned_version,
        content_length=byte_count,
        sha256=digest.hexdigest(),
    ), metadata


def _download(client: Any, config: CloudInferenceConfig, key: str, destination: Path) -> ObjectProvenance:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        provenance, _ = _snapshot_stream(client, config, key, handle.write)
    return provenance


def _read_snapshot_bytes(client: Any, config: CloudInferenceConfig, key: str) -> bytes:
    chunks: list[bytes] = []
    _snapshot_stream(client, config, key, chunks.append)
    return b"".join(chunks)


def _safe_relative_path(value: Any, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise CloudIntegrityError(f"{label} must be a non-blank relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise CloudIntegrityError(f"{label} contains an unsafe path")
    return path


def _bundle_artifacts(manifest: Mapping[str, Any]) -> list[tuple[str, PurePosixPath]]:
    """Return declared S3-relative and local-relative artifact paths exactly once."""
    fields = (
        "checkpoint_filename",
        "preprocessor_filename",
        "model_metadata_filename",
        "preprocessing_metadata_filename",
    )
    destinations: set[PurePosixPath] = set()
    artifacts: list[tuple[str, PurePosixPath]] = []
    folds = manifest.get("folds")
    if not isinstance(folds, list):
        raise CloudIntegrityError("bundle manifest folds must be a list")
    for entry in folds:
        if not isinstance(entry, dict):
            raise CloudIntegrityError("bundle manifest has a malformed fold entry")
        number = entry.get("fold_number")
        if not isinstance(number, int) or number < 1:
            raise CloudIntegrityError("bundle manifest fold_number is invalid")
        fold = PurePosixPath(f"fold_{number}")
        for field in fields:
            artifact = _safe_relative_path(entry.get(field), f"fold {number} {field}")
            destination = fold / artifact
            if destination in destinations:
                raise CloudIntegrityError(f"bundle manifest declares duplicate destination: {destination}")
            destinations.add(destination)
            artifacts.append((destination.as_posix(), destination))
    return artifacts


def _download_bundle(client: Any, config: CloudInferenceConfig, bundle_dir: Path) -> tuple[ObjectProvenance, int]:
    manifest_key = f"{config.bundle_prefix}manifest.json"
    manifest_path = bundle_dir / "manifest.json"
    provenance = _download(client, config, manifest_key, manifest_path)
    if provenance.sha256 != config.expected_bundle_manifest_sha256:
        raise CloudIntegrityError("downloaded bundle manifest SHA-256 does not match S3_ML_BUNDLE_MANIFEST_SHA256")
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = validate_neural_survival_bundle_manifest(value)
    except (json.JSONDecodeError, ValueError) as exc:
        raise CloudIntegrityError(f"bundle manifest validation failed: {exc}") from exc
    artifacts = _bundle_artifacts(manifest)
    for relative_key, destination in artifacts:
        _download(client, config, f"{config.bundle_prefix}{relative_key}", bundle_dir / Path(*destination.parts))
    # This verifies every declared internal hash before local inference starts.
    load_neural_survival_bundle(bundle_dir)
    return provenance, len(artifacts)


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def _success_manifest_valid(value: Any, config: CloudInferenceConfig | None = None) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CloudIntegrityError("success manifest must be a JSON object")
    required = {
        "schema_version", "status", "run_id", "created_at_utc", "aws_region", "bucket",
        "inputs", "bundle_prefix", "bundle_manifest_sha256", "bundle_manifest_provenance",
        "prediction_key", "prediction_sha256", "prediction_row_count", "prediction_content_length",
        "eligibility_key", "eligibility_sha256", "eligibility_row_count", "eligibility_content_length", "eligibility_counts_by_status",
        "primary_inference_policy", "include_calibrated_warning", "prediction_source",
        "evaluation_notice", "model_horizon",
    }
    missing = sorted(required.difference(value))
    if missing:
        raise CloudIntegrityError("success manifest is missing: " + ", ".join(missing))
    if value["schema_version"] != SUCCESS_SCHEMA_VERSION or value["status"] != "complete":
        raise CloudIntegrityError("success manifest has unsupported schema version or status")
    if value["prediction_source"] != PREDICTION_SOURCE or value["evaluation_notice"] != EVALUATION_NOTICE:
        raise CloudIntegrityError("success manifest has invalid fixed inference labels")
    if not _RUN_ID_RE.fullmatch(value["run_id"]) or not isinstance(value["bucket"], str) or not value["bucket"]:
        raise CloudIntegrityError("success manifest has invalid run or bucket identity")
    if (
        not isinstance(value["created_at_utc"], str)
        or not value["created_at_utc"].endswith("Z")
        or value["primary_inference_policy"] != PRIMARY_INFERENCE_POLICY
        or not isinstance(value["include_calibrated_warning"], bool)
        or value["model_horizon"] != MAXIMUM_HORIZON
    ):
        raise CloudIntegrityError("success manifest has invalid inference policy fields")
    if not isinstance(value["inputs"], dict) or not isinstance(value["eligibility_counts_by_status"], dict):
        raise CloudIntegrityError("success manifest has malformed input or eligibility sections")
    for field in ("bundle_manifest_sha256", "prediction_sha256", "eligibility_sha256"):
        if not isinstance(value[field], str) or not _SHA256_RE.fullmatch(value[field]):
            raise CloudIntegrityError(f"success manifest has invalid {field}")
    for field in ("prediction_row_count", "eligibility_row_count", "prediction_content_length", "eligibility_content_length"):
        if not isinstance(value[field], int) or value[field] < 0:
            raise CloudIntegrityError(f"success manifest has invalid {field}")
    for name in ("health", "metadata"):
        provenance = value["inputs"].get(name)
        if not isinstance(provenance, dict) or not isinstance(provenance.get("s3_key"), str) or not _SHA256_RE.fullmatch(str(provenance.get("sha256", ""))):
            raise CloudIntegrityError(f"success manifest has invalid {name} provenance")
    bundle_provenance = value["bundle_manifest_provenance"]
    if not isinstance(bundle_provenance, dict) or not _SHA256_RE.fullmatch(str(bundle_provenance.get("sha256", ""))):
        raise CloudIntegrityError("success manifest has invalid bundle manifest provenance")
    if config is not None:
        expected = {
            "aws_region": config.aws_region,
            "bucket": config.bucket,
            "run_id": config.run_id,
            "bundle_prefix": config.bundle_prefix,
            "bundle_manifest_sha256": config.expected_bundle_manifest_sha256,
            "prediction_key": f"{config.output_prefix}{PREDICTIONS_FILENAME}",
            "eligibility_key": f"{config.output_prefix}{ELIGIBILITY_FILENAME}",
            "include_calibrated_warning": config.include_calibrated_warning,
            "prediction_source": PREDICTION_SOURCE,
            "evaluation_notice": EVALUATION_NOTICE,
            "model_horizon": MAXIMUM_HORIZON,
        }
        for field, expected_value in expected.items():
            if value[field] != expected_value:
                raise CloudIntegrityError(f"success manifest does not match active configuration: {field}")
    return value


def _read_success_if_present(client: Any, config: CloudInferenceConfig, key: str) -> dict[str, Any] | None:
    try:
        raw = _read_snapshot_bytes(client, config, key)
    except Exception as exc:
        if _is_not_found(exc):
            return None
        raise
    try:
        return _success_manifest_valid(json.loads(raw.decode("utf-8")), config)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError, CloudIntegrityError) as exc:
        if isinstance(exc, CloudIntegrityError):
            raise
        raise CloudIntegrityError("success manifest is not valid UTF-8 JSON") from exc


def _completed_run_matches(client: Any, config: CloudInferenceConfig, manifest: Mapping[str, Any]) -> bool:
    health_head = _head(client, config, config.health_key)
    metadata_head = _head(client, config, config.metadata_key)
    inputs = manifest["inputs"]
    expected = (
        ("health", config.health_key, health_head),
        ("metadata", config.metadata_key, metadata_head),
    )
    for name, key, current_head in expected:
        recorded = inputs.get(name)
        if not isinstance(recorded, dict) or recorded.get("s3_key") != key:
            return False
        current = _head_identity(current_head)
        if recorded.get("etag") != current["etag"] or recorded.get("version_id") != current["version_id"]:
            return False
    return (
        manifest.get("run_id") == config.run_id
        and manifest.get("aws_region") == config.aws_region
        and manifest.get("bucket") == config.bucket
        and manifest.get("bundle_prefix") == config.bundle_prefix
        and manifest.get("bundle_manifest_sha256") == config.expected_bundle_manifest_sha256
        and manifest.get("prediction_key") == f"{config.output_prefix}{PREDICTIONS_FILENAME}"
        and manifest.get("eligibility_key") == f"{config.output_prefix}{ELIGIBILITY_FILENAME}"
        and manifest.get("include_calibrated_warning") is config.include_calibrated_warning
    )


def _put_and_verify_parquet(client: Any, config: CloudInferenceConfig, key: str, path: Path, digest: str) -> int:
    with path.open("rb") as body:
        client.put_object(
            Bucket=config.bucket,
            Key=key,
            Body=body,
            ContentType="application/vnd.apache.parquet",
            Metadata={"sha256": digest, "run-id": config.run_id},
        )
    head = _head(client, config, key)
    metadata = {str(name).lower(): str(value) for name, value in dict(head.get("Metadata", {})).items()}
    if (
        head.get("ContentLength") != path.stat().st_size
        or metadata.get("sha256") != digest
        or metadata.get("run-id") != config.run_id
    ):
        raise CloudIntegrityError(f"uploaded object verification failed for {key}")
    return int(head["ContentLength"])


def _verify_completed_outputs(client: Any, config: CloudInferenceConfig, manifest: Mapping[str, Any], workspace: Path) -> None:
    """Verify completed output bytes and metadata without rewriting the run."""
    expected = (
        ("prediction", PREDICTIONS_FILENAME, manifest["prediction_key"], manifest["prediction_sha256"], manifest["prediction_content_length"]),
        ("eligibility", ELIGIBILITY_FILENAME, manifest["eligibility_key"], manifest["eligibility_sha256"], manifest["eligibility_content_length"]),
    )
    for label, filename, key, expected_sha256, expected_length in expected:
        if key != f"{config.output_prefix}{filename}":
            raise CloudIntegrityError(f"completed {label} key is outside the configured run prefix")
        path = workspace / filename
        with path.open("wb") as handle:
            try:
                provenance, metadata = _snapshot_stream(client, config, key, handle.write)
            except Exception as exc:
                if _is_not_found(exc):
                    raise CloudIntegrityError(f"completed {label} output is missing") from exc
                raise
        if provenance.sha256 != expected_sha256 or provenance.content_length != expected_length:
            raise CloudIntegrityError(f"completed {label} output does not match its success manifest")
        if metadata.get("sha256") != expected_sha256 or metadata.get("run-id") != config.run_id:
            raise CloudIntegrityError(f"completed {label} output has invalid S3 metadata")


def _publish_success(client: Any, config: CloudInferenceConfig, key: str, manifest: Mapping[str, Any]) -> None:
    try:
        client.put_object(
            Bucket=config.bucket,
            Key=key,
            Body=_json_bytes(manifest),
            ContentType="application/json",
            IfNoneMatch="*",
        )
    except Exception as exc:
        if _is_precondition_failed(exc):
            raise ConcurrentPublicationError("another worker published this run's success marker first") from exc
        raise


def _build_success_manifest(
    config: CloudInferenceConfig,
    health: ObjectProvenance,
    metadata: ObjectProvenance,
    bundle_manifest: ObjectProvenance,
    summary: BatchInferenceSummary,
    prediction_path: Path,
    eligibility_path: Path,
) -> dict[str, Any]:
    predictions = pd.read_parquet(prediction_path)
    eligibility = pd.read_parquet(eligibility_path)
    counts = {str(name): int(count) for name, count in eligibility["status"].value_counts(dropna=False).sort_index().items()}
    prediction_key = f"{config.output_prefix}{PREDICTIONS_FILENAME}"
    eligibility_key = f"{config.output_prefix}{ELIGIBILITY_FILENAME}"
    value = {
        "schema_version": SUCCESS_SCHEMA_VERSION,
        "status": "complete",
        "run_id": config.run_id,
        "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "aws_region": config.aws_region,
        "bucket": config.bucket,
        "inputs": {"health": asdict(health), "metadata": asdict(metadata)},
        "bundle_prefix": config.bundle_prefix,
        "bundle_manifest_sha256": config.expected_bundle_manifest_sha256,
        "bundle_manifest_provenance": asdict(bundle_manifest),
        "prediction_key": prediction_key,
        "prediction_sha256": _sha256(prediction_path),
        "prediction_row_count": int(len(predictions)),
        "prediction_content_length": prediction_path.stat().st_size,
        "eligibility_key": eligibility_key,
        "eligibility_sha256": _sha256(eligibility_path),
        "eligibility_row_count": int(len(eligibility)),
        "eligibility_content_length": eligibility_path.stat().st_size,
        "eligibility_counts_by_status": counts,
        "primary_inference_policy": PRIMARY_INFERENCE_POLICY,
        "include_calibrated_warning": config.include_calibrated_warning,
        "prediction_source": PREDICTION_SOURCE,
        "evaluation_notice": EVALUATION_NOTICE,
        "model_horizon": MAXIMUM_HORIZON,
        "input_battery_count": summary.input_battery_count,
        "eligible_battery_count": summary.eligible_battery_count,
        "excluded_battery_count": summary.excluded_battery_count,
    }
    _success_manifest_valid(value, config)
    return value


def run_cloud_neural_survival_inference(*, config: CloudInferenceConfig, s3_client: Any) -> CloudInferenceResult:
    """Stage, verify, infer, and publish one immutable cloud inference run."""
    prediction_key = f"{config.output_prefix}{PREDICTIONS_FILENAME}"
    eligibility_key = f"{config.output_prefix}{ELIGIBILITY_FILENAME}"
    success_key = f"{config.output_prefix}{SUCCESS_FILENAME}"
    existing = _read_success_if_present(s3_client, config, success_key)
    if existing is not None:
        if _completed_run_matches(s3_client, config, existing):
            with tempfile.TemporaryDirectory(prefix="neural-survival-cloud-verify-") as workspace_text:
                _verify_completed_outputs(s3_client, config, existing, Path(workspace_text))
            return CloudInferenceResult("already_complete", config.run_id, prediction_key, eligibility_key, success_key, existing["prediction_row_count"], existing["eligibility_row_count"], 0)
        raise CompletedRunConflictError(f"run ID {config.run_id!r} is already complete with different inputs or policy")

    with tempfile.TemporaryDirectory(prefix="neural-survival-cloud-") as workspace_text:
        workspace = Path(workspace_text)
        inputs, bundle, outputs = workspace / "inputs", workspace / "bundle", workspace / "outputs"
        inputs.mkdir()
        bundle.mkdir()
        outputs.mkdir()
        health = _download(s3_client, config, config.health_key, inputs / "health.parquet")
        metadata = _download(s3_client, config, config.metadata_key, inputs / "metadata.csv")
        bundle_manifest, artifact_count = _download_bundle(s3_client, config, bundle)
        prediction_path, eligibility_path = outputs / PREDICTIONS_FILENAME, outputs / ELIGIBILITY_FILENAME
        summary = run_batch_neural_survival_inference(
            health_path=inputs / "health.parquet",
            metadata_path=inputs / "metadata.csv",
            bundle_directory=bundle,
            output_path=prediction_path,
            eligibility_output_path=eligibility_path,
            mode="latest",
            include_calibrated_warning=config.include_calibrated_warning,
            overwrite=False,
        )
        success = _build_success_manifest(config, health, metadata, bundle_manifest, summary, prediction_path, eligibility_path)
        if _put_and_verify_parquet(s3_client, config, prediction_key, prediction_path, success["prediction_sha256"]) != success["prediction_content_length"]:
            raise CloudIntegrityError("verified prediction length differs from success manifest")
        if _put_and_verify_parquet(s3_client, config, eligibility_key, eligibility_path, success["eligibility_sha256"]) != success["eligibility_content_length"]:
            raise CloudIntegrityError("verified eligibility length differs from success manifest")
        _publish_success(s3_client, config, success_key, success)
        return CloudInferenceResult("completed", config.run_id, prediction_key, eligibility_key, success_key, success["prediction_row_count"], success["eligibility_row_count"], artifact_count)
