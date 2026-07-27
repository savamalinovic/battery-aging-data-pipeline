# Neural-survival local batch inference

`scripts/run_neural_survival_batch_local.py` combines the health-cycle Parquet,
battery metadata, and frozen five-fold bundle into local batch predictions. It
does not train, tune, calibrate, or create OOF values.

The baseline is the mean `capacity_ah` of the first five cycles passing
`apply_ml_cycle_eligibility_policy`; the fifth usable cycle is model entry.
Neither the baseline nor any feature uses future observations or a
full-trajectory maximum.

Before inference, the same `rule_two_of_next_three` event helper used by the
survival cohort audit is applied to the available usable history at the fixed
80% baseline threshold. A candidate crossing is a below-threshold cycle. It
is confirmed only when at least two of the following three usable cycles are
also below threshold. The stored warning cycle is the candidate crossing cycle
(not the later confirmation observation). It is written only to eligibility as
`observed_degradation_warning_cycle`.

In `latest` mode a confirmed endpoint receives status
`endpoint_already_observed` and no neural RUL prediction. `all_landmarks`
retains all valid pre-event landmarks but emits none at or after that stored
candidate cycle. For non-event histories it includes the training-compatible
final pre-boundary landmark and the latest current cycle; the latter is the
documented extra production key.

Eligibility records all supplied IDs with a stable status and reason:
`eligible`, `endpoint_already_observed`, `missing_metadata`,
`metadata_without_health_rows`, `health_rows_present_but_all_excluded`, or
`insufficient_usable_cycles`. Thus metadata-only batteries are not described
as health-quality failures.

Predictions are deterministically ordered by `battery_id`, `prediction_cycle`.
They contain only frozen-ensemble predictions and the fixed labels
`five_fold_ensemble_batch_inference` and
`production_inference_not_oof_accuracy`. The output never contains actual RUL,
outcomes, OOF folds, errors, or confidence intervals. Model spread is
disagreement, not calibrated uncertainty. Optional warning calibration adds
warning fields but never replaces primary values.

Before and after Parquet serialization, publication validates finite,
nonnegative RULs, event-cycle arithmetic, finite monotonic probabilities,
model-spread labeling, eligibility reconciliation, and latest one-row-per-
eligible-battery behavior. Temporary paired artifacts are validated before
both are atomically published; `--overwrite` is required for existing files.

Historical parity requires every training landmark key in production
`all_landmarks`; categories match exactly and numeric values use
`rtol=1e-10`, `atol=1e-12`. Only the documented terminal current-cycle extra
key is permitted.

```bash
.venv/bin/python scripts/run_neural_survival_batch_local.py --overwrite
.venv/bin/python scripts/run_neural_survival_batch_local.py --mode all_landmarks --overwrite
```

Current limitations: 200-cycle restricted horizon; exploratory 27-battery,
10-event training cohort; ensemble spread is not calibrated uncertainty.
