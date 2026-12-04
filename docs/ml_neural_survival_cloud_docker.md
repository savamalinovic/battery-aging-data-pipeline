# Cloud neural-survival Docker image

`Dockerfile.ml-cloud` is the standalone S3 execution image for the reviewed,
frozen neural-survival bundle.  It is a strict source-level superset of
`Dockerfile.ml-inference`: it retains the CPU inference runtime and adds only
the S3 wrapper, cloud command, and pinned boto3/python-dotenv runtime.  It
does not contain a model bundle, inputs, outputs, checkpoints, training code,
OOF data, dashboard code, credentials, or account-specific configuration.

The image uses Python 3.12 slim, the official CPU-only PyTorch wheel, and the
non-root `10001:10001` user.  Its exec-form entry point preserves SIGTERM and
the inference command's nonzero exit code.  Inputs and the frozen bundle are
downloaded to a temporary workspace, so normal cloud execution needs no host
mounts.

## LocalStack proof only

LocalStack is an isolated, local S3 emulator used to prove the cloud contract;
it is not part of the ML image and it is never an AWS deployment.  The seeder
and integration verifier require an explicit local/emulated endpoint such as
`http://localhost:4566` or `http://localstack:4566`, and reject real AWS
endpoints before making requests.  They use only standard dummy AWS credential
variables for LocalStack.  `AWS_ENDPOINT_URL_S3` is passed to boto3 only when
set, and is never written to `_SUCCESS.json`.

Build the image (in WSL, Docker Desktop must be running and your user needs
access to the Docker daemon):

```bash
sudo docker build --file Dockerfile.ml-cloud --tag nasa-battery-ml-cloud:local .
```

`sudo` works as a diagnostic path, but membership in Docker's group is also
root-equivalent.  A `permission denied` error for `/var/run/docker.sock` means
that Docker Desktop integration, the daemon, or the current user's daemon
permission must be fixed before this optional integration proof can run.

Start and clean up the isolated emulator:

```bash
docker compose -p nasa-battery-ml-cloud-test -f compose.ml-cloud-test.yaml up -d --wait
docker compose -p nasa-battery-ml-cloud-test -f compose.ml-cloud-test.yaml down -v
```

The compose file pins `localstack/localstack:3.8.1`, exposes only port 4566,
enables only S3, uses an isolated network, has no persistent volume, and has a
health check.

Seed the versioned test bucket.  The script uploads the health parquet,
metadata CSV, manifest, and exactly the manifest's 20 declared artifacts.  It
preserves bundle-relative paths, writes SHA-256 metadata, verifies the
manifest hash, and rejects traversal, duplicate destinations, undeclared
files, and a `latest` model prefix.

```bash
.venv/bin/python scripts/seed_neural_survival_localstack.py \
  --endpoint-url http://localhost:4566 \
  --bucket local-neural-survival-test
```

For a direct cloud-container run, provide the printed manifest hash and the
explicit immutable input/output configuration.  The container receives no host
data or model mount:

```bash
docker run --rm --network nasa-battery-ml-cloud-test \
  -e AWS_REGION=eu-central-1 \
  -e AWS_ACCESS_KEY_ID=localstack-test \
  -e AWS_SECRET_ACCESS_KEY=localstack-test \
  -e AWS_ENDPOINT_URL_S3=http://localstack:4566 \
  -e S3_BUCKET=local-neural-survival-test \
  -e S3_ML_HEALTH_KEY=inputs/discharge_cycles_health.parquet \
  -e S3_ML_METADATA_KEY=inputs/battery_experiment_metadata.csv \
  -e S3_ML_BUNDLE_PREFIX=models/neural-survival/frozen-v1/ \
  -e S3_ML_BUNDLE_MANIFEST_SHA256='<seeded manifest SHA-256>' \
  -e S3_ML_OUTPUT_PREFIX=outputs/neural-survival/runs/ \
  -e ML_INFERENCE_RUN_ID=local-proof-run \
  -e ML_INCLUDE_CALIBRATED_WARNING=false \
  nasa-battery-ml-cloud:local
```

For the complete explicit proof, including build, LocalStack health, seeding,
local reference inference, semantic output comparison, retry, conflict, and
incomplete-run recovery:

```bash
.venv/bin/python scripts/verify_neural_survival_cloud_container.py \
  --endpoint-url http://localhost:4566 \
  --bucket local-neural-survival-test \
  --run-id local-proof-run
```

The first run writes predictions and eligibility parquet objects, verifies
them, then publishes `_SUCCESS.json` last.  Repeating the identical run ID
returns `already_complete` without rewriting any object.  Reusing that ID with
a changed policy fails without modifying the completed run.  A run prefix with
partial parquet files but no success marker is retried and completed safely.

This phase makes no real AWS calls, does not push to ECR, and does not alter
ECS task definitions or IAM policies.  The future ECS step should use this
unchanged image/CLI contract with an ECS-provided standard boto3 credential
chain and a real versioned S3 configuration; endpoint overrides and LocalStack
dummy credentials remain local-test-only.
