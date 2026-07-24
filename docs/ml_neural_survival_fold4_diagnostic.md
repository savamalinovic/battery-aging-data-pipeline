# Fold 4 neural-survival error diagnostic

> **Post-hoc test-set diagnosis only.** This analysis explains already reported
> out-of-fold errors. It was not used for model, feature, cohort, endpoint, or
> architecture selection and must not be used to retroactively improve the
> reported test result.

## Scope and invariants

The analysis loaded the selected fold-4 checkpoint and its already-fitted
training-only scaler. It did not call a training routine or fit/refit a scaler.
Neither diagnostic battery was excluded or relabeled. No dashboard, AWS, or
production-pipeline file was changed.

Before any diagnostic artifact was written, the cohort and landmark artifacts
were rebuilt in memory through `ml_health_filtered_usable_cycles_v1`.
Battery IDs, cohort status, event flags/dates, baselines, thresholds, landmark
keys/targets/weights, and all 11 features matched the existing artifacts.
Categorical and integer fields used strict equality; numeric fields used
absolute tolerance `1e-12` and zero relative tolerance.

The selected candidate is `hidden32_16_dropout_lr1e3`: hidden layers
`[32, 16]`, dropout `0.2`, learning rate
`0.001`, and `1252` trainable
parameters. Its best validation NLL was `0.73793906` at
epoch `500`. Stored metadata explicitly records
`test_data_used_for_selection = false`.

| role | battery_count | event_battery_count | battery_ids |
| --- | --- | --- | --- |
| train | 17 | 6 | B0006, B0007, B0018, B0025, B0026, B0027, B0028, B0029, B0033, B0034, B0040, B0046, B0047, B0049, B0053, B0054, B0055 |
| validation | 5 | 2 | B0005, B0031, B0038, B0048, B0056 |
| test | 5 | 2 | B0030, B0032, B0036, B0045, B0051 |

- Training batteries: B0006, B0007, B0018, B0025, B0026, B0027, B0028, B0029, B0033, B0034, B0040, B0046, B0047, B0049, B0053, B0054, B0055
- Validation batteries: B0005, B0031, B0038, B0048, B0056
- Test batteries: B0030, B0032, B0036, B0045, B0051
- Scaler fitting: training landmarks only; the loaded scaler has 239 training
  rows and the stored means/variances were rechecked against those rows.
- Model fitting: training batteries only.
- Early stopping: validation batteries only.
- Architecture selection: validation NLL only. The architecture-search row,
  selected-fold metrics, model metadata, and checkpoint agree.
- B0045 and B0051: test-only, so neither participated in scaler fitting,
  training, early stopping, or architecture selection.

## Fold-4 event-battery error

Both event batteries are systematically overestimated on average. More
importantly, short-term event risk moves in the wrong direction: the 10-cycle
event probability is high at the first landmark and collapses near the event.
Predicted EOL cycles are not temporally stable, and later median predictions
pin to the 200-cycle horizon.

| battery_id | landmarks | event_cycle | expected_bias | expected_mae | median_bias | median_mae | first_p10 | final_p10 | expected_eol_range | median_200_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0045 | 4 | 21 | 120.083 | 120.639 | 143.75 | 146.75 | 0.973714 | 0.202874 | 172.104 | 0.75 |
| B0051 | 3 | 14 | 143.326 | 143.326 | 133.333 | 133.333 | 0.807209 | 0.00640863 | 161.452 | 0.666667 |

## Landmark-level diagnostic

Positive errors mean RUL was overestimated. Expected RUL is the restricted
mean through 200 cycles; no tail beyond 200 cycles is extrapolated.

| battery_id | prediction_cycle | event_cycle | actual_remaining_duration | predicted_restricted_expected_rul | predicted_median_rul | expected_rul_error | median_rul_error | predicted_expected_eol_cycle | predicted_median_eol_cycle | event_probability_10 | event_probability_20 | event_probability_50 | event_probability_100 | event_probability_200 | sample_weight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0045 | 5 | 21 | 16 | 14.8886 | 10 | -1.11137 | -6 | 19.8886 | 15 | 0.973714 | 0.97374 | 0.974277 | 0.974319 | 0.979401 | 0.25 |
| B0045 | 10 | 21 | 11 | 162.745 | 200 | 151.745 | 189 | 172.745 | 210 | 0.189275 | 0.191698 | 0.193503 | 0.19686 | 0.397779 | 0.25 |
| B0045 | 15 | 21 | 6 | 176.993 | 200 | 170.993 | 194 | 191.993 | 215 | 0.113571 | 0.116735 | 0.118216 | 0.122093 | 0.346574 | 0.25 |
| B0045 | 19 | 21 | 2 | 160.705 | 200 | 158.705 | 198 | 179.705 | 219 | 0.202874 | 0.204484 | 0.205295 | 0.207378 | 0.395461 | 0.25 |
| B0051 | 7 | 14 | 7 | 43.1813 | 10 | 36.1813 | 3 | 50.1813 | 17 | 0.807209 | 0.80786 | 0.826383 | 0.827473 | 0.870626 | 0.333333 |
| B0051 | 12 | 14 | 2 | 198.163 | 200 | 196.163 | 198 | 210.163 | 212 | 0.00886428 | 0.00913948 | 0.00920957 | 0.00975448 | 0.139423 | 0.333333 |
| B0051 | 13 | 14 | 1 | 198.633 | 200 | 197.633 | 199 | 211.633 | 213 | 0.00640863 | 0.00668311 | 0.00674713 | 0.00727034 | 0.12817 | 0.333333 |

## Checkpoint reproduction

The checkpoint was reconstructed from stored metadata as an 11-input,
`[32, 16]` hidden-layer network with
`20` conditional-hazard outputs. Logits, hazards,
survival, median RUL, restricted expected RUL, and all requested horizon
probabilities were regenerated without retraining. The largest absolute
difference from stored selected OOF predictions was
`5.96046448e-08` (acceptance tolerance `1e-6`).

## Feature-distribution shift

The table below ranks each battery's five largest shifts by the maximum
absolute z-score produced by the **loaded fold-4 training-only scaler**.
`group_original_*` columns remain in physical/original feature units;
`group_scaled_*` and z-score columns are transformed values. The complete
11-feature × five-comparison-group table is in
`data/ml/neural_survival_fold4_feature_shift.parquet`.

| comparison_group | feature_name | train_original_mean | train_original_std | train_original_min | train_original_max | group_original_mean | group_original_min | group_original_max | group_scaled_mean | maximum_absolute_training_scaled_z_score | fraction_outside_training_original_min_max | fraction_absolute_training_scaled_z_gt_2 | fraction_absolute_training_scaled_z_gt_3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0045 | capacity_ah | 1.43965 | 0.302006 | 0.74074 | 2.00053 | 0.790863 | 0.740726 | 0.840935 | -2.14824 | 2.31426 | 0.25 | 0.75 | 0 |
| B0045 | capacity_lag_1 | 1.44156 | 0.298887 | 0.758958 | 2.01328 | 0.800387 | 0.750405 | 0.858101 | -2.1452 | 2.31243 | 0.25 | 0.75 | 0 |
| B0045 | capacity_rolling_mean_5 | 1.44418 | 0.299398 | 0.758383 | 2.01752 | 0.816424 | 0.758595 | 0.918832 | -2.09674 | 2.28989 | 0 | 0.75 | 0 |
| B0045 | capacity_slope_5 | -0.000789036 | 0.026766 | -0.0892096 | 0.24387 | -0.0168228 | -0.055194 | 0.00231093 | -0.599034 | 2.03261 | 0 | 0.25 | 0 |
| B0045 | duration_rolling_mean_5 | 3457.1 | 1288.3 | 1372.18 | 6546.6 | 5444.36 | 5250.38 | 5743.99 | 1.54255 | 1.77513 | 0 | 0 | 0 |
| B0051 | capacity_rolling_std_5 | 0.0327761 | 0.0576585 | 0.000701698 | 0.54893 | 0.0990623 | 0.0288792 | 0.235954 | 1.14964 | 3.52382 | 0 | 0.333333 | 0.333333 |
| B0051 | capacity_lag_1 | 1.44156 | 0.298887 | 0.758958 | 2.01328 | 0.892989 | 0.826559 | 1.00928 | -1.83538 | 2.05763 | 0 | 0.666667 | 0 |
| B0051 | capacity_ah | 1.43965 | 0.302006 | 0.74074 | 2.00053 | 0.872798 | 0.826559 | 0.956566 | -1.87694 | 2.03005 | 0 | 0.666667 | 0 |
| B0051 | capacity_rolling_mean_5 | 1.44418 | 0.299398 | 0.758383 | 2.01752 | 0.910963 | 0.855563 | 1.00842 | -1.78098 | 1.96602 | 0 | 0 | 0 |
| B0051 | avg_temperature_rolling_mean_5 | 29.5492 | 12.1395 | 8.08658 | 52.8911 | 11.5199 | 11.4275 | 11.7022 | -1.48517 | 1.49279 | 0 | 0 | 0 |

## Protocol representation

Metadata verifies B0045 is in the 4 °C, 1 A constant-current
`group_45_46_47_48` capacity-threshold experiment. B0051 is in the 4 °C, 2 A
constant-current `group_49_50_51_52` software-crash experiment. These facts
come from `configs/battery_experiment_metadata.csv`, not hardcoded inference.

| battery_id | experiment_group | ambient_temperature_c | discharge_current_a | cutoff_voltage_v | termination_type | same_group_train_ids | same_group_validation_ids | exact_full_protocol_train_ids |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0045 | group_45_46_47_48 | 4 | 1 | 2 | capacity_threshold | B0046, B0047 | B0048 |  |
| B0051 | group_49_50_51_52 | 4 | 2 | 2.5 | software_crash | B0049 |  |  |

The experiment groups are represented in training (B0046/B0047 for B0045;
B0049 for B0051), and B0048 supplies an additional validation reference for
B0045's group. No training battery is an exact six-field match because cutoff
voltage is battery-specific within each group. This is partial protocol
coverage, not complete replication of either held-out battery's protocol.

## Target and event-quality evidence

The target below is the target actually used by
`survival_landmark_dataset.parquet`, traced through the survival-cohort audit
and health-filtered cycle timeline. The independent EOL audit is shown too
because its baseline construction differs for B0051. No event was relabeled.
The `ml_cycle_eligibility_policy` column names the authoritative ML timeline;
`comparison_audit_policy` names the independent anomaly-sensitive raw audit.

| battery_id | persistent_event_confirmed | cohort_event_cycle | independent_audit_event_cycle | event_cycle_difference | cohort_baseline_capacity_ah | independent_audit_baseline_capacity_ah | baseline_absolute_difference_ah | baseline_relative_difference | event_cycle_has_bad_flags | software_crash_termination | first_crossing_before_model_entry | first_crossing_persistently_confirmed | audit_policy_disagreement | ml_cycle_eligibility_policy | comparison_audit_policy | early_causal_baseline_capacity_ah | relative_80pct_threshold_capacity_ah | first_candidate_crossing_cycle | first_candidate_crossing_capacity_ah | validated_event_cycle | event_capacity_ah | two_of_next_three_below_count | usable_pre_event_cycles | capacities_immediately_before_crossing_ah | capacities_immediately_after_crossing_ah | event_cycle_bad_flags | termination_type | event_quality_audit_baseline_ah | event_quality_audit_event_cycle | audit_lineage_baseline_difference_ah | target_quality_classification | target_quality_rationale |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0045 | True | 21 | 22 | 1 | 0.918832 | 0.918832 | 0 | 0 | True | False | False | True | True | ml_health_filtered_usable_cycles_v1 | raw_event_quality_audit_policy | 0.918832 | 0.735066 | 21 | 0.730853 | 21 | 0.730853 | 3 | 15 | 0.754490,0.750405,0.740726 | 0.728726,0.716102,0.712920 | bad_capacity_jump | capacity_threshold | 0.918832 | 22 | 0 | target is supported but unusual | The cohort event is persistently confirmed, but the independent raw audit dates the event one cycle apart; an event-cycle candidate has bad-cycle flags under one of the policies. |
| B0051 | True | 14 | 11 | 3 | 1.00842 | 1.07575 | 0.0673229 | 0.0667605 | False | True | True | False | True | ml_health_filtered_usable_cycles_v1 | raw_event_quality_audit_policy | 1.00842 | 0.806739 | 1 | 0.643474 | 14 | 0.802572 | 3 | 7 | 0.843127,0.826559,0.835268 | 0.783922,0.791076,0.765454 |  | software_crash | 1.07575 | 11 | -0.0673229 | target requires manual review | Manual review is required because the two policies date the event more than one cycle apart; the baseline capacities differ by more than 5% relative to the cohort baseline. |

B0045's crossing at cycle 21 is its first health-filtered crossing and is
confirmed by the next usable capacities. The independent EOL audit flags that
cycle as `bad_capacity_jump`, makes it ineligible under that audit's rules, and
dates the persistent event at cycle 22. Because the subsequent values remain
below threshold, this one-cycle lineage discrepancy makes the target unusual
rather than unsupported. It is also earlier than B0046 (40), B0047 (29), and
validation battery B0048 (45).

B0051's first below-threshold usable cycle is cycle 1, but it rebounds and does
not pass persistence. The stored event at cycle 14 is confirmed by subsequent
usable measurements and has no event-cycle bad flags. However, the first
health-filtered capacity (0.643474 Ah) materially lowers the stored five-cycle
baseline, while the independent EOL audit reports a 1.075746 Ah baseline and
cycle-11 event. Combined with software-crash termination, this warrants manual
review; the crash alone does not invalidate the measurement-defined event.
B0049, the same-group training battery, has an even earlier stored event
(cycle 10), so B0051 is not uniquely early within its represented protocol.

## Comparators

Comparator selection was performed separately by closest protocol and by
Euclidean distance between per-battery mean vectors in the fold-4
training-scaled feature space. Only train/validation batteries were eligible.
Feature neighbor selection received no event indicator, event cycle, or RUL;
outcomes were attached after selection for description only. Neighbors are
descriptive and do not establish causation.

| target_battery_id | comparator_method | comparator_rank | battery_id | fold_role | experiment_group | ambient_temperature_c | discharge_profile_type | discharge_current_a | cutoff_voltage_v | termination_type | same_experiment_group | exact_full_protocol_match | protocol_distance | feature_distance | event_observed | landmark_count | event_cycle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0045 | closest_experimental_protocol | 1 | B0046 | train | group_45_46_47_48 | 4 | constant_current | 1 | 2.2 | capacity_threshold | True | False | 0.2 | 4.66916 | True | 8 | 40 |
| B0045 | closest_experimental_protocol | 2 | B0047 | train | group_45_46_47_48 | 4 | constant_current | 1 | 2.5 | capacity_threshold | True | False | 0.5 | 3.68 | True | 6 | 29 |
| B0045 | closest_experimental_protocol | 3 | B0048 | validation | group_45_46_47_48 | 4 | constant_current | 1 | 2.7 | capacity_threshold | True | False | 0.7 | 3.57379 | True | 9 | 45 |
| B0045 | closest_experimental_protocol | 4 | B0053 | train | group_53_54_55_56 | 4 | constant_current | 2 | 2 | capacity_threshold | False | False | 4.33333 | 4.43021 | False | 11 |  |
| B0045 | closest_experimental_protocol | 5 | B0054 | train | group_53_54_55_56 | 4 | constant_current | 2 | 2.2 | capacity_threshold | False | False | 4.53333 | 2.73325 | False | 21 |  |
| B0045 | nearest_scaled_feature_summary | 1 | B0054 | train | group_53_54_55_56 | 4 | constant_current | 2 | 2.2 | capacity_threshold | False | False | 4.53333 | 2.73325 | False | 21 |  |
| B0045 | nearest_scaled_feature_summary | 2 | B0055 | train | group_53_54_55_56 | 4 | constant_current | 2 | 2.5 | capacity_threshold | False | False | 4.83333 | 3.04391 | False | 20 |  |
| B0045 | nearest_scaled_feature_summary | 3 | B0056 | validation | group_53_54_55_56 | 4 | constant_current | 2 | 2.7 | capacity_threshold | False | False | 5.03333 | 3.43699 | False | 20 |  |
| B0045 | nearest_scaled_feature_summary | 4 | B0048 | validation | group_45_46_47_48 | 4 | constant_current | 1 | 2.7 | capacity_threshold | True | False | 0.7 | 3.57379 | True | 9 | 45 |
| B0045 | nearest_scaled_feature_summary | 5 | B0047 | train | group_45_46_47_48 | 4 | constant_current | 1 | 2.5 | capacity_threshold | True | False | 0.5 | 3.68 | True | 6 | 29 |
| B0051 | closest_experimental_protocol | 1 | B0049 | train | group_49_50_51_52 | 4 | constant_current | 2 | 2 | software_crash | True | False | 0.5 | 2.59834 | True | 2 | 10 |
| B0051 | closest_experimental_protocol | 2 | B0055 | train | group_53_54_55_56 | 4 | constant_current | 2 | 2.5 | capacity_threshold | False | False | 5 | 1.90997 | False | 20 |  |
| B0051 | closest_experimental_protocol | 3 | B0056 | validation | group_53_54_55_56 | 4 | constant_current | 2 | 2.7 | capacity_threshold | False | False | 5.2 | 2.28011 | False | 20 |  |
| B0051 | closest_experimental_protocol | 4 | B0054 | train | group_53_54_55_56 | 4 | constant_current | 2 | 2.2 | capacity_threshold | False | False | 5.3 | 1.66553 | False | 21 |  |
| B0051 | closest_experimental_protocol | 5 | B0047 | train | group_45_46_47_48 | 4 | constant_current | 1 | 2.5 | capacity_threshold | False | False | 5.33333 | 3.90585 | True | 6 | 29 |
| B0051 | nearest_scaled_feature_summary | 1 | B0054 | train | group_53_54_55_56 | 4 | constant_current | 2 | 2.2 | capacity_threshold | False | False | 5.3 | 1.66553 | False | 21 |  |
| B0051 | nearest_scaled_feature_summary | 2 | B0055 | train | group_53_54_55_56 | 4 | constant_current | 2 | 2.5 | capacity_threshold | False | False | 5 | 1.90997 | False | 20 |  |
| B0051 | nearest_scaled_feature_summary | 3 | B0056 | validation | group_53_54_55_56 | 4 | constant_current | 2 | 2.7 | capacity_threshold | False | False | 5.2 | 2.28011 | False | 20 |  |
| B0051 | nearest_scaled_feature_summary | 4 | B0049 | train | group_49_50_51_52 | 4 | constant_current | 2 | 2 | software_crash | True | False | 0.5 | 2.59834 | True | 2 | 10 |
| B0051 | nearest_scaled_feature_summary | 5 | B0048 | validation | group_45_46_47_48 | 4 | constant_current | 1 | 2.7 | capacity_threshold | False | False | 5.53333 | 3.73714 | True | 9 | 45 |

## Battery-specific conclusions

### B0045

- **Feature distribution shift? Yes, material.** The evidence is the ranked
  training-scaled z-scores and out-of-range fractions above, even though its
  broader experiment group is represented.
- **Protocol poorly represented? Partly, but not absent.** Two same-group
  batteries are in training and one is in validation; the exact 2.0 V
  six-field protocol is held out.
- **Event unusually early? Yes for its group.** Cycle 21 precedes group
  references at cycles 29, 40, and 45.
- **Target questionable? Some uncertainty; supported but unusual.** The cohort
  crossing is persistently confirmed, while the independent EOL audit flags
  cycle 21 as a capacity jump and moves the event to cycle 22.
- **Failure to increase short-term hazard? Yes.** The 10-cycle event
  probability falls from 0.973714 to 0.202874 while actual RUL falls from 16
  to 2 cycles.
- **200-cycle saturation? Yes after the first landmark.** Three of four median
  RUL values equal 200 and restricted means rise to 161-177 cycles. The
  horizon caps the reported RUL, but the low predicted event probability
  shows the deeper problem is the learned hazard response, not only the cap.
- **Overall category: combination of the above.** The dominant evidence is
  model generalization failure under a shifted held-out trajectory, with
  partial protocol/domain shift; target evidence is not the primary cause.

### B0051

- **Feature distribution shift? Yes, material.** Multiple features occupy
  extreme locations under the training-only scaler.
- **Protocol poorly represented? Partly, but not absent.** Same-group,
  same-temperature/current, software-crash battery B0049 is in training, but
  only one such training battery exists and the 2.5 V exact protocol is held
  out.
- **Event unusually early? Globally yes, protocol-conditionally no.** Cycle 14
  is early relative to most fold-4 training events, but B0049 fails at cycle
  10.
- **Target questionable? Important uncertainty.** Persistence supports the
  stored event, but baseline sensitivity, disagreement with the independent
  event audit, and crash termination justify manual review without automatic
  exclusion.
- **Failure to increase short-term hazard? Yes, strongly.** The 10-cycle event
  probability falls from 0.807209 to 0.006409 while actual RUL falls from 7
  to 1 cycle.
- **200-cycle saturation? Yes.** The final two median RUL values equal 200 and
  restricted means exceed 198 cycles. Again, the cap exposes rather than
  creates the inverted hazard response.
- **Overall category: combination of the above.** Model generalization/domain
  shift and target uncertainty all contribute; the evidence is insufficient
  to attribute the error primarily to the crash or to invalidate the target.

## Recommendations (not implemented)

### Corrections required because of a bug

No prediction-reproduction, split-leakage, scaler, or checkpoint bug was
found. The event-date discrepancy for B0045 and the differing B0051
baseline/event date between the cohort artifact and independent EOL audit are
explicit policy disagreements. They preserve important uncertainty but are
not automatically target bugs and are not a basis for changing this reported
test result.

### Optional modeling experiments

- Add protocol features or improve protocol encoding, preserving grouped
  evaluation.
- Compare a reduced feature set and a smaller architecture.
- Add monotonic or temporal-consistency regularization so predicted risk is
  discouraged from falling as degradation evidence accumulates.
- Treat software-crash batteries as a predeclared sensitivity cohort rather
  than automatically excluding them.
- Compare against a non-neural survival baseline.
- Revise event-quality policy only if independently justified and applied
  prospectively, never from these test errors.

### Data limitations code cannot solve

- Obtain more batteries from the 4 °C, 1 A and 4 °C, 2 A protocols, especially
  software-crash and battery-specific cutoff variants.
- One same-group training battery is not enough to characterize B0051's
  protocol variability or separate protocol effects from target uncertainty.

## Plots

- [b0045_predicted_vs_actual_rul.png](images/ml_neural_survival_fold4_diagnostic/b0045_predicted_vs_actual_rul.png)
- [b0045_first_final_survival_curves.png](images/ml_neural_survival_fold4_diagnostic/b0045_first_final_survival_curves.png)
- [b0045_top_feature_shift.png](images/ml_neural_survival_fold4_diagnostic/b0045_top_feature_shift.png)
- [b0051_predicted_vs_actual_rul.png](images/ml_neural_survival_fold4_diagnostic/b0051_predicted_vs_actual_rul.png)
- [b0051_first_final_survival_curves.png](images/ml_neural_survival_fold4_diagnostic/b0051_first_final_survival_curves.png)
- [b0051_top_feature_shift.png](images/ml_neural_survival_fold4_diagnostic/b0051_top_feature_shift.png)
- [fold4_event_battery_error_comparison.png](images/ml_neural_survival_fold4_diagnostic/fold4_event_battery_error_comparison.png)
- [protocol_representation_summary.png](images/ml_neural_survival_fold4_diagnostic/protocol_representation_summary.png)

## Generated artifacts

- `data/ml/neural_survival_fold4_diagnostic.parquet`
- `data/ml/neural_survival_fold4_feature_shift.parquet`
- `data/ml/neural_survival_fold4_comparators.parquet`
- `docs/ml_neural_survival_fold4_diagnostic.md`
- `docs/images/ml_neural_survival_fold4_diagnostic/`
