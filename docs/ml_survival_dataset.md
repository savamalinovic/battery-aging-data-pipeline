# Causal landmark survival dataset

This dataset supports exploratory dynamic survival predictions. It does not implement PyTorch training and does not modify the cohort decision, production SOH logic, dashboard, or AWS code.

## Construction

- Cohort statuses included: `incident_event`, `right_censored`.
- Target: `relative_capacity_le_80pct_early_baseline` with `rule_two_of_next_three`.
- A landmark uses the current and previous usable discharge observations only.
- Regular landmarks are spaced every 5 usable observations from model entry.
- Model entry and the final usable observation strictly before the event or censor boundary are forced into the dataset.
- Event landmarks stop strictly before the validated event; censored landmarks stop strictly before the final usable censor cycle. The censor cycle is retained as the target boundary. A landmark on that same cycle would have zero remaining duration, so it is excluded by the required positive-duration rule.
- Original discharge-cycle numbers define landmarks, slopes, and remaining durations.
- Each battery's row weights sum to one, so long trajectories do not dominate solely by producing more landmarks.

The original request also asked to include the final usable censor cycle as a landmark. That is mathematically incompatible with `remaining_observed_duration = censor_cycle - prediction_cycle` and the requirement to exclude durations less than or equal to zero. This build gives precedence to the positive-duration invariant and includes the last valid pre-censor landmark instead.

## Overall summary

- Total landmark rows: **368**
- Eligible batteries: **27**
- Event batteries: **10**
- Censored batteries: **17**
- Dataset validation: **passed**

## Landmark rows per battery

| battery_id | event_observed | experiment_group | termination_type | landmark_rows | first_landmark | final_landmark | minimum_remaining_duration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | True | fy08q4_05_06_07_18 | capacity_threshold | 21 | 5 | 105 | 1 |
| B0006 | True | fy08q4_05_06_07_18 | capacity_threshold | 12 | 5 | 60 | 1 |
| B0007 | True | fy08q4_05_06_07_18 | capacity_threshold | 25 | 5 | 124 | 1 |
| B0018 | True | fy08q4_05_06_07_18 | capacity_threshold | 16 | 5 | 77 | 1 |
| B0025 | False | group_25_26_27_28 | no_eol_stated | 6 | 5 | 27 | 1 |
| B0026 | False | group_25_26_27_28 | no_eol_stated | 6 | 5 | 27 | 1 |
| B0027 | False | group_25_26_27_28 | no_eol_stated | 6 | 5 | 27 | 1 |
| B0028 | False | group_25_26_27_28 | no_eol_stated | 6 | 5 | 27 | 1 |
| B0029 | False | group_29_30_31_32 | no_eol_stated | 8 | 5 | 39 | 1 |
| B0030 | False | group_29_30_31_32 | no_eol_stated | 8 | 5 | 39 | 1 |
| B0031 | False | group_29_30_31_32 | no_eol_stated | 8 | 5 | 39 | 1 |
| B0032 | False | group_29_30_31_32 | no_eol_stated | 8 | 5 | 39 | 1 |
| B0033 | False | group_33_34_36 | capacity_threshold | 38 | 6 | 196 | 1 |
| B0034 | False | group_33_34_36 | capacity_threshold | 39 | 6 | 196 | 1 |
| B0036 | False | group_33_34_36 | capacity_threshold | 39 | 6 | 196 | 1 |
| B0038 | False | group_38_39_40 | capacity_threshold | 9 | 5 | 46 | 1 |
| B0040 | False | group_38_39_40 | capacity_threshold | 9 | 5 | 44 | 1 |
| B0045 | True | group_45_46_47_48 | capacity_threshold | 4 | 5 | 19 | 2 |
| B0046 | True | group_45_46_47_48 | capacity_threshold | 8 | 5 | 39 | 1 |
| B0047 | True | group_45_46_47_48 | capacity_threshold | 6 | 5 | 28 | 1 |
| B0048 | True | group_45_46_47_48 | capacity_threshold | 9 | 5 | 44 | 1 |
| B0049 | True | group_49_50_51_52 | software_crash | 2 | 7 | 9 | 1 |
| B0051 | True | group_49_50_51_52 | software_crash | 3 | 7 | 13 | 1 |
| B0053 | False | group_53_54_55_56 | capacity_threshold | 11 | 5 | 54 | 1 |
| B0054 | False | group_53_54_55_56 | capacity_threshold | 21 | 5 | 101 | 1 |
| B0055 | False | group_53_54_55_56 | capacity_threshold | 20 | 6 | 101 | 1 |
| B0056 | False | group_53_54_55_56 | capacity_threshold | 20 | 6 | 101 | 1 |

## Missing values per feature

| feature | missing_values |
| --- | --- |
| cycle_since_model_entry | 0 |
| capacity_ah | 0 |
| early_baseline_capacity_ah | 0 |
| relative_capacity | 0 |
| capacity_lag_1 | 0 |
| capacity_rolling_mean_5 | 0 |
| capacity_rolling_std_5 | 0 |
| capacity_slope_5 | 0 |
| avg_temperature_rolling_mean_5 | 0 |
| voltage_drop_rolling_mean_5 | 0 |
| duration_rolling_mean_5 | 0 |

## Remaining-duration distribution

| statistic | cycles |
| --- | --- |
| minimum | 1 |
| p25 | 15 |
| median | 35 |
| mean | 52.818 |
| p75 | 81 |
| maximum | 191 |

## Rows by experiment group

| experiment_group | landmark_rows |
| --- | --- |
| fy08q4_05_06_07_18 | 74 |
| group_25_26_27_28 | 24 |
| group_29_30_31_32 | 32 |
| group_33_34_36 | 116 |
| group_38_39_40 | 18 |
| group_45_46_47_48 | 27 |
| group_49_50_51_52 | 5 |
| group_53_54_55_56 | 72 |

## Rows by termination type

| termination_type | landmark_rows |
| --- | --- |
| capacity_threshold | 307 |
| no_eol_stated | 56 |
| software_crash | 5 |

## Software-crash sensitivity

| comparison | landmark_rows | eligible_batteries | event_batteries | censored_batteries |
| --- | --- | --- | --- | --- |
| including software-crash batteries | 368 | 27 | 10 | 17 |
| excluding software-crash batteries | 363 | 25 | 8 | 17 |

Software-crash termination is preserved as protocol context only. It does not create an event; crash-terminated batteries are event batteries only when the previously audited measurements independently validated the selected endpoint.

## Feature boundary

The model feature list is deliberately low-dimensional and excludes `battery_id`, protocol metadata, `reference_capacity_ah`, `soh`, `eol_flag`, `life_stage`, `rul_cycles_actual`, and `capacity_fade_from_initial_percent`. Protocol fields are preserved for later evaluation but are not encoded as model features.
