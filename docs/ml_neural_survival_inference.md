# Frozen neural-survival inference bundle

The runtime bundle contains only the five frozen shared-risk PyTorch fold checkpoints, each saved preprocessor, metadata, and a deterministic `manifest.json`. It does not train, select, fit, or alter a model. The primary policy is the uncalibrated arithmetic mean of five survival curves over 20 ten-cycle intervals (maximum 200 cycles). Derived primary RUL values come from that averaged curve. Fold spread is explicitly model disagreement, not a confidence interval or calibrated uncertainty.

The [local run guide](local_run.md#regenerate-the-evaluated-model-and-inference-bundle) generates the required selected checkpoints and fold calibration results. With those inputs available, build the bundle:

```bash
.venv/bin/python scripts/build_neural_survival_bundle_local.py
```

Every checkpoint, preprocessor, model metadata file, and preprocessing metadata file is SHA-256 checked before deserialization. Loading also requires exact agreement between manifest and metadata for the architecture name, hidden layers, dropout, risk-head bias, parameter count when present, feature order, transformed feature order, and 20 interval count. A build writes and validates a temporary bundle before replacement; a failed validation leaves the previously valid destination bundle intact. With unchanged sources the manifest content and all artifact hashes are identical.

## Inputs and optional warning

`load_neural_survival_bundle()` reconstructs CPU eval-mode models. Each fold uses its own saved raw-feature policy and preprocessor. `battery_id` is output metadata only, never a neural feature. Normal inference requires `prediction_cycle` and the declared raw features, rejects duplicate/missing/unexpected fields and outcome/censor fields, and never requires event data. Core inputs must be finite. Protocol numeric missingness continues to use the frozen preprocessor’s established missing-indicator handling.

`include_calibrated_warning=False` is the default. Enabling it separately applies each fold’s frozen validation-fitted beta and emits `warning_*` values; it never changes the uncalibrated primary output. `warning_rul_q25` is an event-time quantile, not a confidence interval.

## OOF versus ensemble artifacts

Run:

```bash
.venv/bin/python scripts/run_neural_survival_inference_local.py
```

`data/ml/neural_survival_oof_dashboard_predictions.parquet` is the only artifact for dashboard accuracy or predicted-versus-actual graphs. It contains only the established outer-fold OOF values and is labeled `outer_fold_oof`. Before export, its `(battery_id, prediction_cycle)` keys must exactly equal the survival landmark dataset keys, with no duplicates, equal row counts, and one constant fold assignment per battery. Missing OOF keys are fatal because a partial OOF export could silently bias an accuracy graph. Censored rows deliberately have null actual event cycle, RUL, and errors.

`data/ml/neural_survival_ensemble_predictions.parquet` is labeled `five_fold_ensemble_diagnostic` and carries an explicit `diagnostic_only_not_honest_oof_or_test_accuracy` notice. It may be used for new-battery or diagnostic inference only; it must not be used for OOF/test accuracy reporting because ensemble members may have seen historical batteries.

The model remains exploratory: 27 batteries, 10 events, a 200-cycle horizon, and uncalibrated model-disagreement spread remain material limitations. The bundle is used by the [Streamlit view](ml_neural_survival_dashboard.md) and the [S3 batch runner](ml_neural_survival_s3.md). See the [AWS deployment notes](aws_deploy.md) for verification status.
