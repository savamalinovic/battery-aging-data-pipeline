# Local neural-survival inference image

`Dockerfile.ml-inference` is a finite, CPU-only batch-inference image for the
frozen five-fold neural-survival bundle. It reuses
`scripts/run_neural_survival_batch_local.py` in `latest` mode, including its
refusal to overwrite outputs unless `--overwrite` is explicit.

The image contains only the runner, inference modules, a compatibility class
needed to deserialize frozen joblib preprocessors, and pinned dependencies. It
does not contain the model bundle, data, predictions, targets, OOF artifacts,
dashboard or training code, AWS credentials, or AWS integration. All inputs,
the frozen bundle, and outputs are runtime mounts.

## CPU-only dependencies

The image uses `python:3.12-slim`. `requirements-ml-inference.txt` pins NumPy
2.4.6, pandas 3.0.3, PyArrow 24.0.0, scikit-learn 1.9.0, joblib 1.5.3, and
`torch==2.13.0+cpu`. It selects the official PyTorch CPU wheel index; no CUDA
or GPU package is requested. SciPy 1.17.1, Narwhals 2.21.2, and threadpoolctl
3.6.0 are scikit-learn runtime dependencies needed to deserialize the frozen
preprocessors.

## Build and run

Run from the repository root with access to the Docker daemon. If the Docker
socket reports `permission denied`, use `sudo docker` where appropriate for
your installation, or use an account that already has daemon access.
Membership in Docker's group grants root-equivalent access to the host.

Use the [README quick start](../README.md#quick-start) to stage the input
Parquet and model bundle in a fresh clone.

```bash
docker build \
  --file Dockerfile.ml-inference \
  --tag nasa-battery-ml-inference:local \
  .

mkdir -p data/ml-inference-output

docker run --rm --user "$(id -u):$(id -g)" \
  --mount type=bind,src="$(pwd)/data/cleaned",dst=/input,readonly \
  --mount type=bind,src="$(pwd)/configs",dst=/config,readonly \
  --mount type=bind,src="$(pwd)/models",dst=/model,readonly \
  --mount type=bind,src="$(pwd)/data/ml-inference-output",dst=/output \
  nasa-battery-ml-inference:local
```

The image defaults to the unprivileged `inference` user (UID/GID 10001).
The local commands use your host UID/GID so the container can write to the
mounted output directory. Expected paths are:

```text
/input/discharge_cycles_health.parquet
/config/battery_experiment_metadata.csv
/model/neural_survival_inference_bundle
/output/neural_survival_batch_predictions.parquet
/output/neural_survival_batch_eligibility.parquet
```

The default mode is `latest`. For the current dataset the expected result is
34 input batteries, 17 prediction batteries/rows, 10
`endpoint_already_observed`, and 7 `metadata_without_health_rows`.

A second normal run fails safely when outputs exist. Use `--overwrite` only
when replacement is intended:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  --mount type=bind,src="$(pwd)/data/cleaned",dst=/input,readonly \
  --mount type=bind,src="$(pwd)/configs",dst=/config,readonly \
  --mount type=bind,src="$(pwd)/models",dst=/model,readonly \
  --mount type=bind,src="$(pwd)/data/ml-inference-output",dst=/output \
  nasa-battery-ml-inference:local --overwrite
```

Missing inputs, a missing bundle, unwritable output, and existing outputs
without `--overwrite` return nonzero. This is a finite batch task and has no
web-server healthcheck.

## Reproduce and verify

```bash
reference_dir="$(mktemp -d)"
.venv/bin/python scripts/run_neural_survival_batch_local.py \
  --output-path "$reference_dir"/neural_survival_batch_predictions.parquet \
  --eligibility-output-path "$reference_dir"/neural_survival_batch_eligibility.parquet

.venv/bin/python scripts/verify_neural_survival_docker_outputs.py \
  --reference-predictions "$reference_dir"/neural_survival_batch_predictions.parquet \
  --reference-eligibility "$reference_dir"/neural_survival_batch_eligibility.parquet \
  --container-predictions data/ml-inference-output/neural_survival_batch_predictions.parquet \
  --container-eligibility data/ml-inference-output/neural_survival_batch_eligibility.parquet \
  --reference-bundle-manifest models/neural_survival_inference_bundle/manifest.json \
  --container-bundle-manifest models/neural_survival_inference_bundle/manifest.json
```

The verifier checks exact keys, strings/categories, nullable eligibility
fields, source labels, forbidden target/OOF/error fields, and every numeric
field at `rtol=1e-7`, `atol=1e-8`. Its successful summary reports prediction
and eligibility row counts, maximum numeric difference and column, exact
numeric equality status, and the manifest SHA-256 when supplied. It does not
compare Parquet bytes because serialization metadata may differ.

## Scope and interpretation

This image performs production batch inference, not OOF evaluation. The frozen
model has a 200-cycle horizon and was trained exploratorily on a 27-battery,
10-event cohort. Ensemble spread is model disagreement, not confidence or
uncertainty.
