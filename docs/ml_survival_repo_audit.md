# ML Survival Repository Audit

Audit date: 2026-07-23

## Scope and conclusion

This audit prepares the repository for a future PyTorch discrete-time survival
model for remaining useful life (RUL) or end-of-life (EOL) prediction. It does
not add a model or change the existing pipeline.

The best current starting point is
`data/cleaned/discharge_cycles_health.parquet`, joined to selected cycle-level
fields from `data/cleaned/cycle_summary.parquet`. The table is not yet safe to
use directly for survival training. Target construction must use an immutable
capacity reference, null capacities must be excluded, features must be computed
causally, and train/validation/test splits must be made by battery.

The local Parquet files are generated artifacts ignored by Git. Counts in this
document describe the files present at audit time and can change after a
pipeline run.

## Repository structure

| Path | Current role |
|---|---|
| `ingestion/` | Downloads the configured nested ZIP archive and extracts raw NASA `.mat` files into `data/raw/`. |
| `pipeline/raw/` | Loads MATLAB files and parses raw cycles. |
| `pipeline/validation/` | Validates raw cycle structure and measurements. |
| `pipeline/transforms/` | Builds cycle summary, measurement, charge, discharge, and health-filtered discharge tables. |
| `pipeline/analytics/` | Builds battery health, degradation, rolling, EOL, life-stage, temperature, voltage, duration, correlation, quality, and dashboard-manifest outputs. |
| `pipeline/main.py` | Local pipeline orchestrator and main local Parquet writer. |
| `pipeline/cloud_main.py` | Downloads raw `.mat` inputs from S3, invokes the local pipeline, and uploads output Parquet directories to S3. |
| `pipeline/s3_io.py` | S3 prefix download and directory upload helpers. It transfers Parquet files but does not parse them. |
| `scripts/` | Local one-purpose build, inspection, and output-validation scripts. Several scripts read one Parquet input and write one derived Parquet output. |
| `dashboard/` | Existing Streamlit dashboard. `dashboard/app.py` reads configured local Parquet files through pandas. |
| `tests/` | pytest tests for parsing, validation, aggregations, discharge metrics, and limited output schema checks. |
| `data/cleaned/` | Cycle-level and discharge-level cleaned outputs. |
| `data/analytics/` | Derived analytics outputs. |
| `data/quality/` | Invalid-cycle and health-usability outputs. |
| `data/dashboard/` | Dashboard manifest. |
| `docs/` | Project, deployment, dashboard, and data-dictionary documentation. |

There is currently no `ml/`, `models/`, or survival-model package. The existing
`dashboard/pages/` folder contains only `__init__.py`; the dashboard is
implemented primarily in the single `dashboard/app.py` module.

### Dependency management

Dependencies are managed with three unpinned pip requirements files:

- `requirements-ingestion.txt`: `requests`, `boto3`, `python-dotenv`
- `requirements-pipeline.txt`: `pandas`, `numpy`, `scipy`, `pyarrow`,
  `boto3`, `python-dotenv`, `matplotlib`, `plotly`
- `requirements-dashboard.txt`: `streamlit`, `pandas`, `pyarrow`, `plotly`,
  `python-dotenv`

`Dockerfile.pipeline` installs `requirements-pipeline.txt` on Python 3.12.
There is no `pyproject.toml`, Poetry, Pipenv, Conda environment, lock file, or
current PyTorch dependency. A separate `requirements-ml.txt` is preferable for
the future modeling stack so the production data-pipeline image does not
acquire training dependencies.

## Data flow and Parquet I/O

The main local flow is:

```text
data/raw/*.mat
  -> pipeline/raw + pipeline/validation
  -> cycle_summary + measurement_readings + invalid_cycles
  -> discharge_cycles
  -> discharge_cycles_health + health_quality_summary
  -> analytics summaries
  -> dashboard_manifest
```

`pipeline/main.py` writes the current cleaned, quality, analytics, and dashboard
outputs with `DataFrame.to_parquet(..., index=False)`. It also writes
`cycle_metadata.parquet` as a duplicate of `cycle_summary.parquet`.

The scripts under `scripts/` provide local partial rebuilds. Most analytics
scripts read `data/cleaned/discharge_cycles.parquet`; the full main pipeline
instead passes the health-filtered discharge frame to analytics functions.
`scripts/build_discharge_cycles_local.py` reads `cycle_summary.parquet` and
writes `discharge_cycles.parquet`. `scripts/build_data_quality_summary_local.py`
reads cycle summary and invalid cycles. `scripts/validate_outputs.py` reads and
checks the expected output files.

The dashboard paths are centralized in `dashboard/config.py`.
`dashboard/app.py` loops over those paths and reads existing files with
`pandas.read_parquet`. The dashboard currently has no ML prediction input or
output.

`pipeline/cloud_main.py` uses the local pipeline, then uploads all `.parquet`
files below `data/cleaned`, `data/analytics`, `data/quality`, and
`data/dashboard`. It does not currently have a distinct ML artifact or
prediction prefix.

`charge_cycles.parquet` exists locally and a charge transform exists, but the
current `pipeline/main.py` does not write that file. Treat it as potentially
stale until its provenance is made explicit.

## Current Parquet inventory

This inventory includes every project Parquet file under `data/` at audit time.
Parquet fixtures inside `.venv` are intentionally excluded.

### Cleaned data

| File | Rows | Columns | Column names |
|---|---:|---:|---|
| `data/cleaned/cycle_summary.parquet` | 7,565 | 20 | `battery_id`, `cycle_index`, `operation_type`, `start_time`, `ambient_temperature`, `duration_seconds`, `sample_count`, `reference_capacity_ah`, `capacity_ah`, `soh`, `eol_flag`, `avg_voltage`, `start_voltage`, `end_voltage`, `voltage_drop`, `avg_current`, `avg_temperature`, `max_temperature`, `temperature_delta_to_ambient`, `is_valid` |
| `data/cleaned/cycle_metadata.parquet` | 7,565 | 20 | `battery_id`, `cycle_index`, `operation_type`, `start_time`, `ambient_temperature`, `duration_seconds`, `sample_count`, `reference_capacity_ah`, `capacity_ah`, `soh`, `eol_flag`, `avg_voltage`, `start_voltage`, `end_voltage`, `voltage_drop`, `avg_current`, `avg_temperature`, `max_temperature`, `temperature_delta_to_ambient`, `is_valid` |
| `data/cleaned/charge_cycles.parquet` | 2,815 | 15 | `battery_id`, `charge_cycle_number`, `cycle_index`, `start_time`, `ambient_temperature`, `duration_seconds`, `sample_count`, `avg_voltage`, `start_voltage`, `end_voltage`, `avg_current`, `avg_temperature`, `max_temperature`, `temperature_delta_to_ambient`, `is_valid` |
| `data/cleaned/discharge_cycles.parquet` | 2,794 | 33 | `battery_id`, `discharge_cycle_number`, `cycle_index`, `start_time`, `capacity_ah`, `reference_capacity_ah`, `initial_capacity_ah`, `previous_capacity_ah`, `soh`, `soh_relative_to_initial`, `eol_flag`, `capacity_change_from_initial_ah`, `capacity_change_from_initial_percent`, `capacity_fade_from_initial_ah`, `capacity_fade_from_initial_percent`, `capacity_change_from_previous_ah`, `capacity_change_from_previous_percent`, `capacity_fade_from_previous_ah`, `capacity_fade_from_previous_percent`, `capacity_fade_ah`, `capacity_fade_percent`, `duration_seconds`, `start_voltage`, `end_voltage`, `voltage_drop`, `avg_voltage`, `avg_current`, `avg_temperature`, `max_temperature`, `temperature_delta_to_ambient`, `life_stage`, `rul_cycles_actual`, `is_valid` |
| `data/cleaned/discharge_cycles_health.parquet` | 2,224 | 45 | `battery_id`, `discharge_cycle_number`, `cycle_index`, `start_time`, `capacity_ah`, `reference_capacity_ah`, `initial_capacity_ah`, `previous_capacity_ah`, `soh`, `soh_relative_to_initial`, `eol_flag`, `capacity_change_from_initial_ah`, `capacity_change_from_initial_percent`, `capacity_fade_from_initial_ah`, `capacity_fade_from_initial_percent`, `capacity_change_from_previous_ah`, `capacity_change_from_previous_percent`, `capacity_fade_from_previous_ah`, `capacity_fade_from_previous_percent`, `capacity_fade_ah`, `capacity_fade_percent`, `duration_seconds`, `start_voltage`, `end_voltage`, `voltage_drop`, `avg_voltage`, `avg_current`, `avg_temperature`, `max_temperature`, `temperature_delta_to_ambient`, `life_stage`, `rul_cycles_actual`, `is_valid`, `raw_previous_capacity_ah`, `raw_capacity_change_from_previous_ah`, `bad_capacity_non_positive`, `bad_capacity_too_low`, `bad_capacity_too_high`, `bad_capacity_jump`, `bad_duration`, `excluded_from_health_analytics`, `health_exclusion_reason`, `original_discharge_cycle_number`, `capacity_change_from_reference_ah`, `capacity_change_from_reference_percent` |
| `data/cleaned/measurement_readings.parquet` | 7,376,834 | 21 | `battery_id`, `cycle_index`, `operation_type`, `start_time`, `sample_index`, `current_charge`, `current_measured`, `temperature_measured`, `time`, `voltage_charge`, `voltage_measured`, `current_load`, `voltage_load`, `battery_current_real`, `battery_current_imag`, `battery_impedance_real`, `battery_impedance_imag`, `current_ratio_real`, `current_ratio_imag`, `sense_current_real`, `sense_current_imag` |

`cycle_summary` and `cycle_metadata` contain the same row count and schema.
The cycle summary, cycle metadata, charge, discharge, and measurement tables
cover 34 batteries. The health-filtered table covers 26 batteries.
`measurement_readings` is potentially useful for later sequence or curve-shape
features, but it is much larger and is not needed for the first cycle-summary
survival baseline.

### Quality data

| File | Rows | Columns | Column names |
|---|---:|---:|---|
| `data/quality/invalid_cycles.parquet` | 69 | 7 | `battery_id`, `cycle_index`, `operation_type`, `error_code`, `error_description`, `severity`, `excluded_from_analytics` |
| `data/quality/health_quality_summary.parquet` | 34 | 7 | `battery_id`, `total_discharge_cycles`, `plausible_discharge_cycles`, `excluded_discharge_cycles`, `bad_cycle_percent`, `usable_for_health_analytics`, `health_exclusion_reason` |

The health-quality rules retain batteries with at least 20 plausible discharge
cycles and less than 20% bad cycles. They currently mark 26 of 34 batteries as
usable.

### Analytics data

| File | Rows | Columns | Column names |
|---|---:|---:|---|
| `data/analytics/battery_health_summary.parquet` | 26 | 15 | `battery_id`, `first_capacity_ah`, `final_capacity_ah`, `capacity_loss_ah`, `capacity_loss_percent`, `initial_soh`, `final_soh`, `total_discharge_cycles`, `cycle_below_80_soh`, `eol_cycle`, `reached_eol`, `avg_degradation_rate_per_cycle`, `avg_discharge_duration_seconds`, `duration_loss_percent`, `health_rank` |
| `data/analytics/degradation_summary.parquet` | 26 | 12 | `battery_id`, `initial_capacity_ah`, `final_capacity_ah`, `absolute_capacity_change_ah`, `relative_capacity_change_percent`, `absolute_capacity_drop_ah`, `relative_capacity_drop_percent`, `avg_drop_per_cycle_ah`, `early_avg_capacity_ah`, `late_avg_capacity_ah`, `early_to_late_capacity_change_ah`, `early_to_late_capacity_change_percent` |
| `data/analytics/rolling_degradation_summary.parquet` | 2,224 | 15 | `battery_id`, `discharge_cycle_number`, `capacity_ah`, `soh`, `rolling_capacity_5`, `rolling_soh_5`, `capacity_fade_from_previous_percent`, `capacity_fade_from_initial_percent`, `degradation_acceleration_percent`, `absolute_capacity_drop_percent`, `avg_temperature`, `temperature_delta_to_ambient`, `duration_seconds`, `life_stage`, `eol_flag` |
| `data/analytics/soh_eol_summary.parquet` | 26 | 10 | `battery_id`, `initial_soh_percent`, `final_soh_percent`, `min_soh_percent`, `avg_soh_percent`, `cycle_below_80_soh`, `eol_cycle`, `capacity_at_eol_ah`, `soh_at_eol_percent`, `rul_available` |
| `data/analytics/life_stage_summary.parquet` | 63 | 11 | `battery_id`, `life_stage`, `cycle_count`, `avg_capacity_ah`, `avg_soh_percent`, `avg_duration_seconds`, `avg_voltage_drop`, `avg_temperature`, `avg_temperature_delta_to_ambient`, `avg_re_ohm`, `avg_rct_ohm` |
| `data/analytics/temperature_summary.parquet` | 89 | 7 | `battery_id`, `life_stage`, `avg_working_temperature`, `max_working_temperature`, `avg_temperature_delta_to_ambient`, `temperature_change_within_stage`, `delta_to_ambient_change_within_stage` |
| `data/analytics/voltage_summary.parquet` | 89 | 9 | `battery_id`, `life_stage`, `avg_start_voltage`, `avg_end_voltage`, `avg_voltage`, `avg_voltage_drop`, `voltage_drop_change_within_stage`, `correlation_voltage_drop_capacity`, `correlation_voltage_drop_soh` |
| `data/analytics/discharge_duration_summary.parquet` | 26 | 8 | `battery_id`, `initial_duration_seconds`, `final_duration_seconds`, `avg_duration_seconds`, `duration_loss_seconds`, `duration_loss_percent`, `corr_duration_capacity`, `corr_duration_soh` |
| `data/analytics/correlation_summary.parquet` | 270 | 8 | `scope`, `battery_id`, `x_metric`, `y_metric`, `correlation_method`, `correlation_value`, `sample_count`, `interpretation` |
| `data/analytics/data_quality_summary.parquet` | 34 | 9 | `battery_id`, `total_cycles`, `valid_cycles`, `invalid_cycles`, `quality_score_percent`, `invalid_discharge_cycles`, `invalid_impedance_cycles`, `top_error_code`, `usable_for_health_analytics` |

The battery-level and life-stage analytics are descriptive outputs over a
partly or fully observed trajectory. They should not be joined into training
features because fields such as final capacity, EOL cycle, health rank, and
whole-life averages contain future information.

### Dashboard data

| File | Rows | Columns | Column names |
|---|---:|---:|---|
| `data/dashboard/dashboard_manifest.parquet` | 15 | 6 | `dataset_name`, `file_path`, `required_for_mvp`, `dashboard_section`, `grain`, `description` |

## Survival-readiness findings

### Cohort and event coverage

- `discharge_cycles_health.parquet` has 2,224 rows across 26 batteries, with
  24 to 196 retained discharge cycles per battery.
- `soh_eol_summary.parquet` identifies 15 batteries with an observed 70% EOL
  crossing and 11 right-censored batteries.
- Nine of the 15 observed EOL batteries have `eol_cycle == 1`. These batteries
  enter the retained dataset already at or below EOL and do not provide a
  learnable pre-EOL trajectory from the current observation origin.
- Only six batteries have an observed EOL after cycle 1. The 2,224 cycle rows
  are repeated observations, not 2,224 independent units. This is a very small
  effective sample for evaluation and for a flexible neural model.
- Post-EOL cycles remain in the health table. A survival risk set must stop at
  the first EOL crossing.

Before training, define whether the intended population includes batteries that
are already aged when observation begins. For an inception-style RUL model,
exclude batteries at EOL on the first usable cycle. For a delayed-entry model,
the true prior age is needed; it is not represented by the current
`discharge_cycle_number`.

### Data quality and leakage risks

1. **Null capacity passes the current health filter.** There are 21 rows with
   null `capacity_ah`, all for B0052, and all have
   `excluded_from_health_analytics == False`. Comparisons such as
   `capacity_ah <= 0` do not flag `NaN`. These rows also produce null SOH and
   capacity-change fields. Add an explicit missing-capacity exclusion before
   building an ML cohort.
2. **Future-derived reference capacity.**
   `build_discharge_cycles_health()` defines `reference_capacity_ah` as the
   maximum capacity over the battery's full retained trajectory. That uses
   future observations and makes SOH and EOL labels unsuitable for a causal
   prediction pipeline. Use the immutable configured nominal capacity
   (`pipeline/reference_capacity.py`, currently 2.0 Ah by default), or a
   baseline reference computed only from a declared initial calibration
   window.
3. **Current target placeholder is empty.** `rul_cycles_actual` is null for all
   2,224 health rows. It is not currently a usable target.
4. **`start_time` is stored as a string.** Parse and validate it before deriving
   elapsed-time features.
5. **First-row lag nulls are expected.** `previous_capacity_ah` and related
   one-step changes are null at trajectory starts; imputation and missingness
   indicators should be fitted on training batteries only.
6. **Existing rolling metrics are trailing and therefore causal**, but their
   SOH input inherits the future-reference issue. Recompute all ML features in
   a dedicated builder and add tests that prove no future row affects an
   earlier feature.
7. **Random row splits would leak battery identity and trajectory state.**
   Split by `battery_id`, and fit scalers/imputers on the training batteries
   only.

## Proposed modeling table and features

Use one row per prediction landmark `(battery_id, landmark_cycle)`, with all
features computed from observations at or before the landmark. A landmark must
occur before the event and after a configurable minimum history window.

### Direct cycle features

- `discharge_cycle_number` and optionally elapsed days from the first retained
  timestamp
- current `capacity_ah`
- current SOH computed from an immutable nominal or baseline reference
- `duration_seconds`
- `start_voltage`, `end_voltage`, `voltage_drop`, `avg_voltage`
- `avg_current`
- `avg_temperature`, `max_temperature`,
  `temperature_delta_to_ambient`
- `ambient_temperature` and `sample_count`, joined from `cycle_summary` on
  `(battery_id, cycle_index)`

### Causal history features

- one-cycle lags and signed changes for capacity, duration, voltage drop, and
  temperature
- trailing 5-, 10-, and 20-cycle mean, standard deviation, minimum, maximum,
  and linear slope for capacity/SOH
- trailing means and slopes for duration, voltage, current, and temperature
- capacity change from a fixed initial calibration reference
- observation count and time since the previous discharge
- missingness indicators for every imputed numeric feature

Keep the first baseline intentionally small. Curve-shape features from
`measurement_readings.parquet` and preceding-charge features from
`charge_cycles.parquet` can be evaluated later after the cycle-summary target
and validation design are stable.

### Columns not suitable as predictors

Do not use `eol_flag`, `rul_cycles_actual`, `life_stage`, EOL summary fields,
whole-life aggregates, final values, health rank, or any statistic computed
using rows after the landmark. Do not use `battery_id` as a numeric or
categorical predictor; retain it only for grouping, splitting, and auditing.
The existing full-trajectory `reference_capacity_ah`, derived SOH, and
full-trajectory initial/fade aliases must be replaced or recomputed causally.

## Proposed target construction

Use an explicit EOL definition before generating labels:

```text
event = first retained discharge cycle where
        capacity_ah / immutable_reference_capacity_ah <= 0.70
```

The immutable reference should initially be the configured nominal capacity
(currently 2.0 Ah unless a battery-specific value is supplied). Record the EOL
threshold and reference provenance in dataset metadata. Do not calculate the
reference using the full observed sequence.

For each battery:

1. Sort valid retained discharges by original cycle order.
2. Exclude rows with missing or implausible capacity and document any resulting
   gaps. Preserve both original and retained discharge-cycle numbers.
3. Find the first EOL crossing. If it exists, set `event_observed = 1` and
   `event_cycle` to that cycle. Otherwise set `event_observed = 0` and
   `censor_cycle` to the final observed usable discharge cycle.
4. Remove observations after the first event from the survival risk set.
5. Create landmarks only where the configured minimum history is available and
   the battery is still event-free.
6. For a landmark at cycle `t`, features may use cycles `<= t`. The target
   begins at `t + 1`; this prevents current-cycle capacity from directly
   defining a same-cycle label.
7. Define observed RUL for event cases as `event_cycle - t`. For censored cases,
   store the censoring horizon as `censor_cycle - t`, not a fabricated RUL.

For a discrete-time hazard model with future bins `k = 1..K`:

```text
event_bin[k] = 1 only when the first EOL occurs in future bin k
at_risk[k]   = 1 while that bin is observable and before/through the event
```

Event cases contribute zero hazards before their event bin and one at the event
bin. Right-censored cases contribute zero hazards only through their observable
censoring bin; loss after censoring is masked. Choose and version bin edges
(for example, one discharge cycle per bin initially, or wider bins if event
counts are too sparse).

Splits must be group-based by battery. Because only six currently usable events
occur after cycle 1, report per-split event counts and use grouped
cross-validation or leave-one-battery-out evaluation for early experiments.
Any neural result should be compared with simple non-neural survival and
degradation baselines, and uncertainty from the small cohort must be stated.

## Recommended new files and folders

```text
ml/
  __init__.py
  config.py
  data/
    __init__.py
    build_survival_dataset.py
    features.py
    targets.py
    splits.py
  models/
    __init__.py
    # discrete_time.py added only when model implementation begins
  training/
    __init__.py
    # train.py, losses.py, and metrics.py added with the model

configs/
  ml_survival.yaml

tests/ml/
  test_survival_cohort.py
  test_survival_features.py
  test_survival_targets.py
  test_survival_splits.py

data/ml/
  .gitkeep

requirements-ml.txt
```

Recommended generated outputs:

- `data/ml/survival_landmarks.parquet`: one row per prediction landmark with
  causal features and scalar event/censor metadata
- `data/ml/survival_targets.parquet`: long or packed-bin hazard targets and
  at-risk masks keyed by landmark
- `data/ml/split_assignments.parquet`: versioned battery-level split assignment
- `data/ml/dataset_manifest.json`: source fingerprints, feature list, target
  definition, bin edges, cohort rules, and build timestamp

Keep dataset construction separate from model code. The builder should accept
paths/configuration, return deterministic outputs, and never import Streamlit.
The dashboard should eventually read a stable prediction Parquet produced by a
separate inference step rather than importing training code.

## Recommended work before model implementation

1. Fix or explicitly handle missing capacity in health filtering and add a
   regression test for `NaN`.
2. Decide and document the immutable capacity reference and EOL definition.
3. Define the inception/delayed-entry policy for the nine batteries already at
   EOL on their first retained cycle.
4. Implement and test only the survival cohort, causal features, targets,
   masks, and battery-level split artifacts.
5. Add schema, uniqueness, monotonic-order, event-count, and no-future-leakage
   tests.
6. Rebuild the data audit after cohort rules are applied and confirm that every
   train/validation/test partition contains an appropriate number of observed
   post-landmark events.
7. Only then add PyTorch and implement the discrete-time survival model.
