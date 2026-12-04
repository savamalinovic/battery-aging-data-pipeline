# Run and rebuild locally

The [README quick start](../README.md#quick-start) uses a small snapshot of the existing project outputs. It runs the CPU batch predictor and both Streamlit prediction views directly from a fresh clone.

## Demo snapshot

The 1.7 MiB archive contains generated dashboard inputs, including `data/cleaned/discharge_cycles_health.parquet`, the causal landmark Parquet, the OOF and ensemble dashboard prediction Parquets, and `models/neural_survival_inference_bundle/`. The metadata CSV comes from `configs/` in the clone. The archive preserves these repo-relative paths. The batch command generates the latest-cycle predictions and their eligibility table locally.

The snapshot uses the NASA PCoE Battery Data Set by B. Saha and K. Goebel (2007) and the five validation-selected fold models from the [shared-risk experiment](ml_shared_risk_neural_survival.md). All 40 archived files matched the Python 3.12 rebuild byte for byte. Run `python -m zipfile -l demo/battery-aging-demo.zip` to inspect the file list before extraction.

## Rebuild from raw data

Use a separate clean checkout from the one used for the demo. The audit and model commands write reports and plots under `docs/` as well as data and model files.

From the repository root, use Python 3.12 with the CPU wheel available for your Linux platform.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ingestion.txt -r requirements-pipeline.txt \
  -r requirements-dashboard.txt -r requirements-ml-inference.txt
cp .env.example .env
```

### Ingest and validate the dataset

Use the full **Battery Data Set** outer ZIP containing the nested battery groups. The URL in `.env.example` comes from the [NASA PCoE repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/). It returned HTTP 403 during verification on 3 December 2026. If you have the original archive, place it at `data/downloads/5.+Battery+Data+Set.zip`. The ingestion command reuses it and extracts 34 MATLAB files.

```bash
python -m ingestion.main
```

The [pinned GitHub mirror](https://github.com/natskiu/Nasa-Battery/tree/563f8eecffb04a94b0c84e29f0159983c482d129/Data) also carries all 34 MATLAB files. Their Git blob hashes match the files extracted from the original NASA archive. With `curl` and `unzip`, download the mirror and extract only the data files. If you already have the 34 `.mat` files, put them directly in `data/raw/`.

```bash
curl --fail --location \
  https://codeload.github.com/natskiu/Nasa-Battery/zip/563f8eecffb04a94b0c84e29f0159983c482d129 \
  --output data/downloads/nasa-battery-mirror.zip
unzip -j data/downloads/nasa-battery-mirror.zip '*/Data/B*.mat' -d data/raw
```

With the MATLAB files in place, run the pipeline and schema checker.

```bash
python -m pipeline.main
python -m scripts.validate_outputs
```

The pipeline writes outputs under `data/cleaned/`, `data/quality/`, `data/analytics/`, and `data/dashboard/`. The schema checker ends with `All required outputs are valid.` The [data dictionary](data_dictionary.md) describes the tables.

### Regenerate the evaluated model and inference bundle

Run the stages in order. The first neural training and architecture search provide the earlier comparator used by the baseline and shared-risk reports. The shared-risk search writes the five selected checkpoints and fitted preprocessors. The calibration step records per-fold coefficients for the optional warning output. Primary batch inference uses the uncalibrated survival curves.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.audit_eol_event_quality
python -m scripts.audit_survival_cohort
python -m scripts.build_survival_dataset_local
python -m scripts.train_neural_survival_local
python -m scripts.search_neural_survival_architectures_local
python -m scripts.compare_survival_baselines_local
python -m scripts.search_shared_risk_neural_survival_local
python -m scripts.calibrate_neural_survival_local
python -m scripts.build_neural_survival_bundle_local
python -m scripts.run_neural_survival_inference_local
```

Expect the causal dataset and OOF and ensemble exports under `data/ml/`, plus the validated `models/neural_survival_inference_bundle/manifest.json`. The [bundle guide](ml_neural_survival_inference.md) explains the outputs. Run the last two commands from the README quick start to produce the batch Parquets and open Streamlit. For a repeat batch run, add `--overwrite` when replacing the previous outputs is intended.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The tests cover parsing, output schemas, survival modeling, feature parity, inference, dashboard data handling, and the S3 publishing contract with an in-memory client.
