#!/usr/bin/env python3
"""Seed only a versioned LocalStack bucket for cloud-image integration tests.

This script never chooses an AWS endpoint.  Its explicit endpoint guard is
kept separate from the cloud runtime because it is test-only safety policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.ml.cloud_neural_survival_inference import CloudIntegrityError, _bundle_artifacts
from pipeline.s3_io import get_s3_client


LOCAL_ENDPOINT_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "localstack", "localstack.localhost"})


class LocalstackSeedError(ValueError):
    """Raised before any S3 mutation when a seed request is unsafe."""


def require_local_endpoint(endpoint_url: str | None) -> str:
    """Return a validated explicit LocalStack/emulator endpoint URL."""
    if endpoint_url is None or not endpoint_url.strip():
        raise LocalstackSeedError("an explicit local/emulated endpoint URL is required")
    parsed = urlparse(endpoint_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise LocalstackSeedError("endpoint URL must be an absolute local/emulated HTTP(S) URL")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname not in LOCAL_ENDPOINT_HOSTS:
        raise LocalstackSeedError("refusing to seed a non-local/emulated endpoint")
    return endpoint_url.strip().rstrip("/")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_key(key: str, label: str) -> str:
    path = PurePosixPath(key)
    if not key or path.is_absolute() or "\\" in key or any(part in {"", ".", ".."} for part in path.parts):
        raise LocalstackSeedError(f"{label} is not a safe relative S3 key")
    return path.as_posix()


def _normal_prefix(prefix: str) -> str:
    value = _safe_key(prefix.rstrip("/"), "bundle prefix")
    if value.rsplit("/", 1)[-1].lower() == "latest":
        raise LocalstackSeedError("bundle prefix must be immutable and must not be latest")
    return value + "/"


def _bundle_uploads(bundle_directory: Path, bundle_prefix: str) -> tuple[Path, list[tuple[Path, str]]]:
    manifest_path = bundle_directory / "manifest.json"
    if not manifest_path.is_file():
        raise LocalstackSeedError(f"bundle manifest does not exist: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        declared = _bundle_artifacts(manifest)
    except (json.JSONDecodeError, CloudIntegrityError) as exc:
        raise LocalstackSeedError(f"bundle manifest is invalid: {exc}") from exc
    destinations: set[str] = set()
    uploads: list[tuple[Path, str]] = []
    for relative_key, relative_path in declared:
        local_path = bundle_directory.joinpath(*relative_path.parts)
        destination = _safe_key(bundle_prefix + relative_key, "bundle artifact destination")
        if destination in destinations:
            raise LocalstackSeedError(f"duplicate bundle destination: {destination}")
        if not local_path.is_file():
            raise LocalstackSeedError(f"manifest-declared artifact is missing: {local_path}")
        destinations.add(destination)
        uploads.append((local_path, destination))
    actual = {
        path.relative_to(bundle_directory).as_posix()
        for path in bundle_directory.rglob("*") if path.is_file()
    }
    expected = {"manifest.json", *(relative_key for relative_key, _ in declared)}
    undeclared = sorted(actual.difference(expected))
    if undeclared:
        raise LocalstackSeedError("bundle directory contains undeclared files: " + ", ".join(undeclared))
    if len(uploads) != 20:
        raise LocalstackSeedError(f"expected exactly 20 manifest-declared bundle artifacts, found {len(uploads)}")
    return manifest_path, uploads


def _put_file(client: Any, bucket: str, key: str, path: Path) -> str:
    digest = _sha256(path)
    with path.open("rb") as body:
        client.put_object(Bucket=bucket, Key=key, Body=body, Metadata={"sha256": digest})
    head = client.head_object(Bucket=bucket, Key=key)
    metadata = {str(name).lower(): str(value) for name, value in dict(head.get("Metadata", {})).items()}
    if metadata.get("sha256") != digest:
        raise LocalstackSeedError(f"uploaded SHA-256 metadata did not verify for {key}")
    return digest


def _create_versioned_bucket(client: Any, bucket: str, region_name: str) -> None:
    try:
        arguments: dict[str, Any] = {"Bucket": bucket}
        if region_name != "us-east-1":
            arguments["CreateBucketConfiguration"] = {"LocationConstraint": region_name}
        client.create_bucket(**arguments)
    except Exception as exc:
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
        if code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
            raise
    client.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
    if client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise LocalstackSeedError("LocalStack did not report bucket versioning as enabled")


def seed_localstack(
    *,
    endpoint_url: str | None,
    bucket: str,
    region_name: str,
    health_path: Path,
    metadata_path: Path,
    bundle_directory: Path,
    health_key: str = "inputs/discharge_cycles_health.parquet",
    metadata_key: str = "inputs/battery_experiment_metadata.csv",
    bundle_prefix: str = "models/neural-survival/frozen-v1/",
    s3_client: Any | None = None,
) -> dict[str, Any]:
    """Create a versioned test bucket and upload exactly the inference inputs."""
    endpoint_url = require_local_endpoint(endpoint_url)
    if not bucket or "/" in bucket or bucket.lower().startswith("arn:"):
        raise LocalstackSeedError("bucket must be a plain test-bucket name")
    health_key = _safe_key(health_key, "health key")
    metadata_key = _safe_key(metadata_key, "metadata key")
    bundle_prefix = _normal_prefix(bundle_prefix)
    if not health_path.is_file() or not metadata_path.is_file():
        raise LocalstackSeedError("health and metadata inputs must both exist as files")
    manifest_path, artifacts = _bundle_uploads(bundle_directory, bundle_prefix)
    client = s3_client if s3_client is not None else get_s3_client(region_name, endpoint_url=endpoint_url)
    _create_versioned_bucket(client, bucket, region_name)
    input_keys = [health_key, metadata_key]
    _put_file(client, bucket, health_key, health_path)
    _put_file(client, bucket, metadata_key, metadata_path)
    manifest_key = bundle_prefix + "manifest.json"
    manifest_sha = _put_file(client, bucket, manifest_key, manifest_path)
    for path, destination in artifacts:
        _put_file(client, bucket, destination, path)
    downloaded = client.get_object(Bucket=bucket, Key=manifest_key)["Body"].read()
    if hashlib.sha256(downloaded).hexdigest() != manifest_sha:
        raise LocalstackSeedError("uploaded manifest SHA-256 did not verify")
    return {
        "bucket": bucket,
        "input_keys": input_keys,
        "bundle_prefix": bundle_prefix,
        "manifest_sha256": manifest_sha,
        "artifact_count": len(artifacts),
        "versioning_status": client.get_bucket_versioning(Bucket=bucket).get("Status"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint-url", required=True)
    parser.add_argument("--bucket", default="local-neural-survival-test")
    parser.add_argument("--region", default="eu-central-1")
    parser.add_argument("--health-path", type=Path, default=ROOT / "data/cleaned/discharge_cycles_health.parquet")
    parser.add_argument("--metadata-path", type=Path, default=ROOT / "configs/battery_experiment_metadata.csv")
    parser.add_argument("--bundle-directory", type=Path, default=ROOT / "models/neural_survival_inference_bundle")
    parser.add_argument("--health-key", default="inputs/discharge_cycles_health.parquet")
    parser.add_argument("--metadata-key", default="inputs/battery_experiment_metadata.csv")
    parser.add_argument("--bundle-prefix", default="models/neural-survival/frozen-v1/")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = seed_localstack(
            endpoint_url=args.endpoint_url, bucket=args.bucket, region_name=args.region,
            health_path=args.health_path, metadata_path=args.metadata_path,
            bundle_directory=args.bundle_directory, health_key=args.health_key,
            metadata_key=args.metadata_key, bundle_prefix=args.bundle_prefix,
        )
    except Exception as exc:
        print(f"LocalStack seeding failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
