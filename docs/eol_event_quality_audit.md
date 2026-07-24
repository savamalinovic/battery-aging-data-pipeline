# EOL event-quality audit

This is a read-only label-quality audit. It does not change the production pipeline, SOH calculation, health filtering, or ML code.

## Method

The early causal baseline is the mean of the first five discharge cycles that have finite positive capacity within the configured 0.5-2.2 Ah audit bounds, positive duration, and `is_valid == True`. The full-trajectory maximum is never used. Existing health bad-cycle rules are reconstructed from the cleaned table; flagged observations remain visible in the candidate evidence output but cannot create or confirm an event.

The candidate table contains 4,162 raw below-threshold observations; 973 are explicitly ineligible because of bad-cycle flags.

## Endpoint/rule summary

| endpoint_definition | validation_rule | observed_events | censored_batteries | first_plausible_below | isolated_crossings_rejected | median_pre_event_usable_cycles |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_capacity_le_1_4_ah | rule_single_crossing | 26 | 8 | 15 | 0 | 0 |
| fixed_capacity_le_1_4_ah | rule_two_of_next_three | 23 | 11 | 15 | 13 | 0 |
| fixed_capacity_le_1_4_ah | rule_three_consecutive | 23 | 11 | 15 | 13 | 0 |
| fixed_capacity_le_1_4_ah | rule_rolling_median_3 | 24 | 10 | 15 | 13 | 3 |
| fixed_capacity_le_1_6_ah | rule_single_crossing | 28 | 6 | 15 | 0 | 0 |
| fixed_capacity_le_1_6_ah | rule_two_of_next_three | 26 | 8 | 15 | 9 | 0.5 |
| fixed_capacity_le_1_6_ah | rule_three_consecutive | 26 | 8 | 15 | 9 | 1 |
| fixed_capacity_le_1_6_ah | rule_rolling_median_3 | 27 | 7 | 15 | 9 | 2 |
| relative_capacity_le_70pct_early_baseline | rule_single_crossing | 10 | 24 | 6 | 0 | 0 |
| relative_capacity_le_70pct_early_baseline | rule_two_of_next_three | 4 | 30 | 6 | 10 | 32 |
| relative_capacity_le_70pct_early_baseline | rule_three_consecutive | 4 | 30 | 6 | 10 | 35.5 |
| relative_capacity_le_70pct_early_baseline | rule_rolling_median_3 | 5 | 29 | 6 | 10 | 49 |
| relative_capacity_le_80pct_early_baseline | rule_single_crossing | 24 | 10 | 8 | 0 | 29 |
| relative_capacity_le_80pct_early_baseline | rule_two_of_next_three | 14 | 20 | 8 | 14 | 48 |
| relative_capacity_le_80pct_early_baseline | rule_three_consecutive | 14 | 20 | 8 | 14 | 48 |
| relative_capacity_le_80pct_early_baseline | rule_rolling_median_3 | 15 | 19 | 8 | 14 | 43 |

## Event counts by experiment group and termination type

### `fixed_capacity_le_1_4_ah` - `rule_single_crossing`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 3 |
| group_25_26_27_28 | 1 |
| group_33_34_36 | 3 |
| group_38_39_40 | 3 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 4 |
| group_53_54_55_56 | 4 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 21 |
| no_eol_stated | 1 |
| software_crash | 4 |

### `fixed_capacity_le_1_4_ah` - `rule_two_of_next_three`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 3 |
| group_33_34_36 | 2 |
| group_38_39_40 | 2 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 4 |
| group_53_54_55_56 | 4 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 19 |
| software_crash | 4 |

### `fixed_capacity_le_1_4_ah` - `rule_three_consecutive`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 3 |
| group_33_34_36 | 2 |
| group_38_39_40 | 2 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 4 |
| group_53_54_55_56 | 4 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 19 |
| software_crash | 4 |

### `fixed_capacity_le_1_4_ah` - `rule_rolling_median_3`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 3 |
| group_33_34_36 | 2 |
| group_38_39_40 | 3 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 4 |
| group_53_54_55_56 | 4 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 20 |
| software_crash | 4 |

### `fixed_capacity_le_1_6_ah` - `rule_single_crossing`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 4 |
| group_25_26_27_28 | 1 |
| group_29_30_31_32 | 1 |
| group_33_34_36 | 3 |
| group_38_39_40 | 3 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 4 |
| group_53_54_55_56 | 4 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 22 |
| no_eol_stated | 2 |
| software_crash | 4 |

### `fixed_capacity_le_1_6_ah` - `rule_two_of_next_three`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 4 |
| group_29_30_31_32 | 1 |
| group_33_34_36 | 3 |
| group_38_39_40 | 2 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 4 |
| group_53_54_55_56 | 4 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 21 |
| no_eol_stated | 1 |
| software_crash | 4 |

### `fixed_capacity_le_1_6_ah` - `rule_three_consecutive`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 4 |
| group_29_30_31_32 | 1 |
| group_33_34_36 | 3 |
| group_38_39_40 | 2 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 4 |
| group_53_54_55_56 | 4 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 21 |
| no_eol_stated | 1 |
| software_crash | 4 |

### `fixed_capacity_le_1_6_ah` - `rule_rolling_median_3`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 4 |
| group_29_30_31_32 | 1 |
| group_33_34_36 | 3 |
| group_38_39_40 | 3 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 4 |
| group_53_54_55_56 | 4 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 22 |
| no_eol_stated | 1 |
| software_crash | 4 |

### `relative_capacity_le_70pct_early_baseline` - `rule_single_crossing`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 2 |
| group_33_34_36 | 2 |
| group_45_46_47_48 | 1 |
| group_49_50_51_52 | 3 |
| group_53_54_55_56 | 2 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 7 |
| software_crash | 3 |

### `relative_capacity_le_70pct_early_baseline` - `rule_two_of_next_three`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 1 |
| group_45_46_47_48 | 1 |
| group_49_50_51_52 | 2 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 2 |
| software_crash | 2 |

### `relative_capacity_le_70pct_early_baseline` - `rule_three_consecutive`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 1 |
| group_45_46_47_48 | 1 |
| group_49_50_51_52 | 2 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 2 |
| software_crash | 2 |

### `relative_capacity_le_70pct_early_baseline` - `rule_rolling_median_3`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 2 |
| group_45_46_47_48 | 1 |
| group_49_50_51_52 | 2 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 3 |
| software_crash | 2 |

### `relative_capacity_le_80pct_early_baseline` - `rule_single_crossing`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 4 |
| group_25_26_27_28 | 1 |
| group_33_34_36 | 3 |
| group_38_39_40 | 2 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 3 |
| group_53_54_55_56 | 3 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 20 |
| no_eol_stated | 1 |
| software_crash | 3 |

### `relative_capacity_le_80pct_early_baseline` - `rule_two_of_next_three`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 4 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 2 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 12 |
| software_crash | 2 |

### `relative_capacity_le_80pct_early_baseline` - `rule_three_consecutive`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 4 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 2 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 12 |
| software_crash | 2 |

### `relative_capacity_le_80pct_early_baseline` - `rule_rolling_median_3`

By experiment group:

| experiment_group | events |
| --- | --- |
| fy08q4_05_06_07_18 | 4 |
| group_38_39_40 | 1 |
| group_41_42_43_44 | 4 |
| group_45_46_47_48 | 4 |
| group_49_50_51_52 | 2 |

By termination type:

| termination_type | events |
| --- | --- |
| capacity_threshold | 13 |
| software_crash | 2 |

## Batteries whose status changes between rules

| endpoint_definition | battery_id | rules_observing_event |
| --- | --- | --- |
| fixed_capacity_le_1_4_ah | B0026 | rule_single_crossing |
| fixed_capacity_le_1_4_ah | B0036 | rule_single_crossing |
| fixed_capacity_le_1_4_ah | B0039 | rule_single_crossing, rule_rolling_median_3 |
| fixed_capacity_le_1_6_ah | B0026 | rule_single_crossing |
| fixed_capacity_le_1_6_ah | B0039 | rule_single_crossing, rule_rolling_median_3 |
| relative_capacity_le_70pct_early_baseline | B0005 | rule_single_crossing, rule_rolling_median_3 |
| relative_capacity_le_70pct_early_baseline | B0034 | rule_single_crossing |
| relative_capacity_le_70pct_early_baseline | B0036 | rule_single_crossing |
| relative_capacity_le_70pct_early_baseline | B0050 | rule_single_crossing |
| relative_capacity_le_70pct_early_baseline | B0055 | rule_single_crossing |
| relative_capacity_le_70pct_early_baseline | B0056 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0026 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0033 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0034 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0036 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0039 | rule_single_crossing, rule_rolling_median_3 |
| relative_capacity_le_80pct_early_baseline | B0040 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0050 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0054 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0055 | rule_single_crossing |
| relative_capacity_le_80pct_early_baseline | B0056 | rule_single_crossing |

## Interpretation

`rule_two_of_next_three` rejected 21 battery/endpoint events accepted by the single-crossing rule. It had 0 status differences from `rule_three_consecutive`, but dated the event earlier in 2 shared events (by at most 7 usable cycles). It is therefore the default audit recommendation: it rejects unconfirmed one-cycle lows while allowing one noisy rebound or missing/flagged raw cycle. `rule_three_consecutive` is stricter, while the trailing median rule detects a smoothed crossing. Software crashes remain censoring mechanisms; they never create an event by documentation alone. A crash-terminated battery is only counted as observed when its usable measurements independently satisfy the selected rule before observation ends.
