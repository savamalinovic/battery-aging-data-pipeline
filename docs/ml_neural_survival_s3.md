# Neural-survival S3 batch inference

`scripts/run_neural_survival_batch_cloud.py` is the S3 wrapper around the
frozen five-fold local batch inference. It does not train, tune, fit
calibration, create OOF output, or change the dashboard.

## Configuration and input layout

The task uses standard boto3 IAM credential resolution (task role, web
identity, profile, and other normal boto3 sources). It never reads custom AWS
access-key environment variables.

```text
AWS_REGION=eu-central-1
S3_BUCKET=<bucket>
S3_ML_HEALTH_KEY=output/cleaned/discharge_cycles_health.parquet
S3_ML_METADATA_KEY=ml/config/battery_experiment_metadata.csv
S3_ML_BUNDLE_PREFIX=models/neural-survival/<immutable-version>/
S3_ML_BUNDLE_MANIFEST_SHA256=<64 lowercase hex characters>
S3_ML_OUTPUT_PREFIX=output/ml/neural-survival/runs/
ML_INFERENCE_RUN_ID=<external-safe-execution-id>
ML_INCLUDE_CALIBRATED_WARNING=false
```

The health Parquet, metadata CSV, and `manifest.json` are downloaded to a
temporary workspace as snapshot-consistent streams. The wrapper requests the
exact `VersionId` when versioning is available; otherwise it uses `IfMatch`
with the HEAD ETag. It verifies the returned identity, ContentLength, streamed
byte count, and local SHA-256. Provenance therefore describes the exact
downloaded object. ETags are identifiers only; this workflow never treats one
as an MD5 hash.

The bundle prefix must end in an immutable version and cannot use `latest`.
The wrapper downloads `manifest.json` first, hashes it before parsing, checks
it against `S3_ML_BUNDLE_MANIFEST_SHA256`, then fetches only the twenty fold
files declared by the manifest, retaining their `fold_N/...` paths. The
existing strict bundle loader verifies each internal artifact hash before
inference.

## Outputs and completion rule

For run ID `RUN`, objects are written below:

```text
<S3_ML_OUTPUT_PREFIX>/RUN/neural_survival_batch_predictions.parquet
<S3_ML_OUTPUT_PREFIX>/RUN/neural_survival_batch_eligibility.parquet
<S3_ML_OUTPUT_PREFIX>/RUN/_SUCCESS.json
```

The Parquet objects use `application/vnd.apache.parquet` with SHA-256 and
run-ID metadata. They are locally validated, uploaded, and verified with
`head_object` before `_SUCCESS.json` is conditionally created last. The
versioned success JSON schema is currently `1.0.0`, sorted deterministically,
and includes output hashes, verified output content lengths, actual row/status
counts, fixed inference labels, policy, 200-cycle horizon, and input/bundle
provenance.

A run is complete only when a valid `_SUCCESS.json` exists. Partial Parquet
uploads without it are incomplete and may be safely replaced by a retry.
Failures never create the marker. A matching completed run returns
`already_complete` only after current input identities are checked and both
Parquet outputs are snapshot-downloaded again. Their bytes, SHA-256 values,
content lengths, and `sha256`/`run-id` metadata must agree with `_SUCCESS`.
Changed configuration or inputs, and missing or altered completed outputs,
fail instead; use a new run ID for recovery. Concurrent success-marker
publication is reported explicitly.

## Local use and limits

For local convenience only, the CLI loads `.env`; importing the script or
module makes no AWS calls.

```bash
.venv/bin/python scripts/run_neural_survival_batch_cloud.py
.venv/bin/python -m pytest tests/test_cloud_neural_survival_inference.py -q -s -p no:cacheprovider
```

The tests use an injected in-memory S3 client and run without AWS credentials.
The [cloud Docker guide](ml_neural_survival_cloud_docker.md) covers the CPU
image and the end-to-end check using LocalStack. Running the ML image on AWS
requires its own ECR image, ECS task definition, and IAM configuration.
