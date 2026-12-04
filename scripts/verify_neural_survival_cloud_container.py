#!/usr/bin/env python3
"""Run the explicit LocalStack proof for the cloud neural-survival image.

This is intentionally an integration command, not a normal test.  It rejects
real endpoints before starting Docker or making any S3 request.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.ml import cloud_neural_survival_inference as cloud
from pipeline.ml.batch_neural_survival_inference import run_batch_neural_survival_inference
from pipeline.s3_io import get_s3_client
from scripts.seed_neural_survival_localstack import require_local_endpoint, seed_localstack
from scripts.verify_neural_survival_docker_outputs import verify_outputs


class CloudContainerVerificationError(RuntimeError):
    """Raised when the explicit container/LocalStack proof does not hold."""


COMPOSE_PROJECT = "nasa-battery-ml-cloud-test"
NETWORK_NAME = "nasa-battery-ml-cloud-test"
IMAGE_TAG = "nasa-battery-ml-cloud:local"
OUTPUT_ROOT = "outputs/neural-survival/runs/"


def _run(command: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=False)


def _must_succeed(command: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    result = _run(command, env=env)
    if result.returncode:
        raise CloudContainerVerificationError(
            f"command failed ({result.returncode}): {' '.join(command)}\n{result.stderr.strip()}"
        )
    return result


def _healthcheck(client: Any, bucket: str) -> None:
    try:
        client.list_buckets()
    except Exception as exc:
        raise CloudContainerVerificationError("LocalStack S3 is not healthy") from exc


def _environment(*, bucket: str, manifest_sha: str, run_id: str, endpoint_url: str, include_warning: bool = False) -> dict[str, str]:
    return {
        "AWS_REGION": "eu-central-1",
        "AWS_DEFAULT_REGION": "eu-central-1",
        "AWS_ACCESS_KEY_ID": "localstack-test",
        "AWS_SECRET_ACCESS_KEY": "localstack-test",
        "AWS_ENDPOINT_URL_S3": endpoint_url,
        "S3_BUCKET": bucket,
        "S3_ML_HEALTH_KEY": "inputs/discharge_cycles_health.parquet",
        "S3_ML_METADATA_KEY": "inputs/battery_experiment_metadata.csv",
        "S3_ML_BUNDLE_PREFIX": "models/neural-survival/frozen-v1/",
        "S3_ML_BUNDLE_MANIFEST_SHA256": manifest_sha,
        "S3_ML_OUTPUT_PREFIX": OUTPUT_ROOT,
        "ML_INFERENCE_RUN_ID": run_id,
        "ML_INCLUDE_CALIBRATED_WARNING": str(include_warning).lower(),
    }


def _container_run(environment: dict[str, str]) -> tuple[int, dict[str, Any], str]:
    command = ["docker", "run", "--rm", "--network", NETWORK_NAME]
    for name, value in sorted(environment.items()):
        command.extend(["--env", f"{name}={value}"])
    command.append(IMAGE_TAG)
    completed = _run(command)
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    payload: dict[str, Any] = {}
    if lines:
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError:
            pass
    return completed.returncode, payload, completed.stderr.strip()


def _download(client: Any, bucket: str, key: str, destination: Path) -> None:
    destination.write_bytes(client.get_object(Bucket=bucket, Key=key)["Body"].read())


def _object_identity(client: Any, bucket: str, key: str) -> tuple[str | None, str | None]:
    head = client.head_object(Bucket=bucket, Key=key)
    return head.get("ETag"), head.get("VersionId")


def _list_run_keys(client: Any, bucket: str, run_id: str) -> list[str]:
    prefix = f"{OUTPUT_ROOT}{run_id}/"
    response = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
    return sorted(item["Key"] for item in response.get("Contents", []))


def _reference_outputs(directory: Path, *, health_path: Path, metadata_path: Path, bundle_directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    prediction, eligibility = directory / cloud.PREDICTIONS_FILENAME, directory / cloud.ELIGIBILITY_FILENAME
    run_batch_neural_survival_inference(
        health_path=health_path, metadata_path=metadata_path, bundle_directory=bundle_directory,
        output_path=prediction, eligibility_output_path=eligibility, mode="latest", overwrite=True,
    )
    return prediction, eligibility


def verify_cloud_container(*, endpoint_url: str, bucket: str, run_id: str, build_image: bool = True) -> dict[str, Any]:
    """Exercise first run, retry, conflict, and incomplete-run recovery."""
    try:
        endpoint_url = require_local_endpoint(endpoint_url)
    except Exception as exc:
        raise CloudContainerVerificationError("refusing a non-local/emulated endpoint") from exc
    if build_image:
        _must_succeed(["docker", "build", "--file", "Dockerfile.ml-cloud", "--tag", IMAGE_TAG, "."])
    _must_succeed(["docker", "compose", "-p", COMPOSE_PROJECT, "-f", "compose.ml-cloud-test.yaml", "up", "--detach", "--wait"])
    client = get_s3_client("eu-central-1", endpoint_url=endpoint_url)
    _healthcheck(client, bucket)
    seeded = seed_localstack(
        endpoint_url=endpoint_url, bucket=bucket, region_name="eu-central-1",
        health_path=ROOT / "data/cleaned/discharge_cycles_health.parquet",
        metadata_path=ROOT / "configs/battery_experiment_metadata.csv",
        bundle_directory=ROOT / "models/neural_survival_inference_bundle",
        s3_client=client,
    )
    host_environment = _environment(bucket=bucket, manifest_sha=seeded["manifest_sha256"], run_id=run_id, endpoint_url=endpoint_url)
    container_environment = _environment(bucket=bucket, manifest_sha=seeded["manifest_sha256"], run_id=run_id, endpoint_url="http://localstack:4566")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="neural-survival-cloud-proof-") as workspace_text:
        workspace = Path(workspace_text)
        reference_prediction, reference_eligibility = _reference_outputs(
            workspace / "reference", health_path=ROOT / "data/cleaned/discharge_cycles_health.parquet",
            metadata_path=ROOT / "configs/battery_experiment_metadata.csv",
            bundle_directory=ROOT / "models/neural_survival_inference_bundle",
        )
        first_code, first, first_stderr = _container_run(container_environment)
        if first_code != 0 or first.get("status") != "completed":
            raise CloudContainerVerificationError(f"first container run failed: {first_stderr or first}")
        prefix = f"{OUTPUT_ROOT}{run_id}/"
        prediction_key, eligibility_key, success_key = (prefix + cloud.PREDICTIONS_FILENAME, prefix + cloud.ELIGIBILITY_FILENAME, prefix + cloud.SUCCESS_FILENAME)
        output_dir = workspace / "container"; output_dir.mkdir()
        _download(client, bucket, prediction_key, output_dir / cloud.PREDICTIONS_FILENAME)
        _download(client, bucket, eligibility_key, output_dir / cloud.ELIGIBILITY_FILENAME)
        _download(client, bucket, success_key, output_dir / cloud.SUCCESS_FILENAME)
        success = cloud._success_manifest_valid(json.loads((output_dir / cloud.SUCCESS_FILENAME).read_text(encoding="utf-8")), cloud.cloud_inference_config_from_env(host_environment))
        semantic = verify_outputs(reference_prediction, reference_eligibility, output_dir / cloud.PREDICTIONS_FILENAME, output_dir / cloud.ELIGIBILITY_FILENAME)
        before_retry = {key: _object_identity(client, bucket, key) for key in (prediction_key, eligibility_key, success_key)}
        retry_code, retry, retry_stderr = _container_run(container_environment)
        after_retry = {key: _object_identity(client, bucket, key) for key in before_retry}
        if retry_code != 0 or retry.get("status") != "already_complete" or before_retry != after_retry:
            raise CloudContainerVerificationError(f"idempotent retry failed: {retry_stderr or retry}")
        conflict_environment = dict(container_environment, ML_INCLUDE_CALIBRATED_WARNING="true")
        conflict_code, _, _ = _container_run(conflict_environment)
        if conflict_code == 0 or {key: _object_identity(client, bucket, key) for key in before_retry} != after_retry:
            raise CloudContainerVerificationError("conflicting completed run was accepted or modified")
        incomplete_run_id = run_id + "-incomplete"
        incomplete_environment = _environment(bucket=bucket, manifest_sha=seeded["manifest_sha256"], run_id=incomplete_run_id, endpoint_url="http://localstack:4566")
        incomplete_prediction_key = f"{OUTPUT_ROOT}{incomplete_run_id}/{cloud.PREDICTIONS_FILENAME}"
        client.put_object(Bucket=bucket, Key=incomplete_prediction_key, Body=b"partial")
        incomplete_code, incomplete, incomplete_stderr = _container_run(incomplete_environment)
        incomplete_success = f"{OUTPUT_ROOT}{incomplete_run_id}/{cloud.SUCCESS_FILENAME}"
        if incomplete_code != 0 or incomplete.get("status") != "completed" or incomplete_success not in _list_run_keys(client, bucket, incomplete_run_id):
            raise CloudContainerVerificationError(f"incomplete run recovery failed: {incomplete_stderr or incomplete}")
    elapsed = time.monotonic() - started
    return {
        "container_exit_code": first_code,
        "run_status": first["status"],
        "prediction_rows": semantic.prediction_row_count,
        "eligibility_rows": semantic.eligibility_row_count,
        "maximum_numeric_difference": semantic.maximum_absolute_numeric_difference,
        "exact_numeric_equality": semantic.every_numeric_value_exact,
        "manifest_sha256": success["bundle_manifest_sha256"],
        "s3_output_keys": _list_run_keys(client, bucket, run_id),
        "success_marker_published": success_key in _list_run_keys(client, bucket, run_id),
        "elapsed_inference_seconds": elapsed,
        "idempotent_retry": retry["status"],
        "conflict_exit_code": conflict_code,
        "incomplete_run_recovery": incomplete["status"],
        "seeded_bundle_artifact_count": seeded["artifact_count"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint-url", required=True, help="Explicit host LocalStack URL, e.g. http://localhost:4566")
    parser.add_argument("--bucket", default="local-neural-survival-test")
    parser.add_argument("--run-id", default="localstack-cloud-proof")
    parser.add_argument("--skip-build", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = verify_cloud_container(endpoint_url=args.endpoint_url, bucket=args.bucket, run_id=args.run_id, build_image=not args.skip_build)
    except Exception as exc:
        print(f"cloud container verification failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
