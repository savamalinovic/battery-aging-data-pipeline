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

## Docker permission prerequisite (this WSL environment)

The current user cannot directly access `/var/run/docker.sock`; plain `docker`
commands fail with permission denied. Choose one of these explicit options:

- Prefix Docker commands with `sudo`. These are the command forms required in
  this environment; enter the sudo password in an interactive terminal.
- Intentionally add the user to Docker's group, then start a new login session:

  ```bash
  sudo usermod -aG docker "$USER"
  # Log out and back in, or start a new login session, before using docker.
  ```

Security note: membership of the `docker` group effectively grants
root-equivalent control of the host. Add users only when that access is
intentional.

## CPU-only dependencies

The image uses `python:3.12-slim`. `requirements-ml-inference.txt` pins NumPy
2.4.6, pandas 3.0.3, PyArrow 24.0.0, scikit-learn 1.9.0, joblib 1.5.3, and
`torch==2.13.0+cpu`. It selects the official PyTorch CPU wheel index; no CUDA
or GPU package is requested. SciPy 1.17.1, Narwhals 2.21.2, and threadpoolctl
3.6.0 are scikit-learn runtime dependencies needed to deserialize the frozen
preprocessors.

## Build and run

```bash
sudo docker build \
  --file Dockerfile.ml-inference \
  --tag nasa-battery-ml-inference:local \
  .

mkdir -p /home/savam/projects/nasa-battery-cloud-pipeline/data/ml-inference-output
sudo chown 10001:10001 /home/savam/projects/nasa-battery-cloud-pipeline/data/ml-inference-output

sudo docker run --rm \
  --mount type=bind,src=/home/savam/projects/nasa-battery-cloud-pipeline/data/cleaned,dst=/input,readonly \
  --mount type=bind,src=/home/savam/projects/nasa-battery-cloud-pipeline/configs,dst=/config,readonly \
  --mount type=bind,src=/home/savam/projects/nasa-battery-cloud-pipeline/models,dst=/model,readonly \
  --mount type=bind,src=/home/savam/projects/nasa-battery-cloud-pipeline/data/ml-inference-output,dst=/output \
  nasa-battery-ml-inference:local
```

The container runs as unprivileged `inference` (UID/GID 10001). It expects:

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
sudo docker run --rm \
  --mount type=bind,src=/home/savam/projects/nasa-battery-cloud-pipeline/data/cleaned,dst=/input,readonly \
  --mount type=bind,src=/home/savam/projects/nasa-battery-cloud-pipeline/configs,dst=/config,readonly \
  --mount type=bind,src=/home/savam/projects/nasa-battery-cloud-pipeline/models,dst=/model,readonly \
  --mount type=bind,src=/home/savam/projects/nasa-battery-cloud-pipeline/data/ml-inference-output,dst=/output \
  nasa-battery-ml-inference:local --overwrite
```

Missing inputs, a missing bundle, unwritable output, and existing outputs
without `--overwrite` return nonzero. This is a finite batch task and has no
web-server healthcheck.

## Reproduce and verify

```bash
mkdir -p /tmp/nasa-neural-survival-reference
.venv/bin/python scripts/run_neural_survival_batch_local.py \
  --output-path /tmp/nasa-neural-survival-reference/neural_survival_batch_predictions.parquet \
  --eligibility-output-path /tmp/nasa-neural-survival-reference/neural_survival_batch_eligibility.parquet

.venv/bin/python scripts/verify_neural_survival_docker_outputs.py \
  --reference-predictions /tmp/nasa-neural-survival-reference/neural_survival_batch_predictions.parquet \
  --reference-eligibility /tmp/nasa-neural-survival-reference/neural_survival_batch_eligibility.parquet \
  --container-predictions /home/savam/projects/nasa-battery-cloud-pipeline/data/ml-inference-output/neural_survival_batch_predictions.parquet \
  --container-eligibility /home/savam/projects/nasa-battery-cloud-pipeline/data/ml-inference-output/neural_survival_batch_eligibility.parquet \
  --reference-bundle-manifest /home/savam/projects/nasa-battery-cloud-pipeline/models/neural_survival_inference_bundle/manifest.json \
  --container-bundle-manifest /home/savam/projects/nasa-battery-cloud-pipeline/models/neural_survival_inference_bundle/manifest.json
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
