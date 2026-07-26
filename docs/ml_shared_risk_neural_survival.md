# Exploratory shared-risk neural survival experiment

## Scope and safeguards

This controlled experiment keeps the selected 80% early-baseline endpoint,
the two-of-next-three validation rule, cohort membership, event labels,
landmarks, sample weights, and existing grouped folds unchanged. It writes
new runtime artifacts under `data/ml/` and
`models/neural_survival_shared_risk_selected/`; existing neural, baseline,
diagnostic, dashboard, AWS, and pipeline artifacts were not overwritten.

There are 27 batteries, including
10 event
batteries, and 368 correlated landmark rows. Conclusions are
exploratory and unstable by design.

For every outer fold, numeric imputation, missing indicators, one-hot
vocabulary, and scaling were fitted on training batteries only. Every
candidate was trained on training batteries only; validation NLL alone drove
early stopping and candidate selection. The outer test rows were evaluated
only after selection. Saved metadata sets
`test_data_used_for_selection = false` and records the training-only
preprocessing fit.

## Fixed candidates

All four candidates used AdamW, weight decay 0.001, the existing discrete-time
survival loss, 20 hazard intervals of 10 cycles, a 200-cycle horizon, equal
total landmark weight per battery, at most 500 epochs, patience 50, and
deterministic execution. Validation ties within 1e-8 were resolved by fewer
trainable parameters, then fewer transformed inputs, then candidate ID.

| fold_number | candidate_id | feature_set | random_seed | hidden_layers | dropout | learning_rate | trainable_parameter_count | transformed_input_dimension | best_epoch | best_validation_nll | selected_for_fold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | shared_core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 124 | 11 | 248 | 1.1432 | False |
| 1 | shared_core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 356 | 11 | 1 | 0.9640 | True |
| 1 | shared_protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 196 | 20 | 80 | 1.0188 | False |
| 1 | shared_protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 500 | 20 | 128 | 1.1134 | False |
| 2 | shared_core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 124 | 11 | 208 | 1.1191 | False |
| 2 | shared_core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 356 | 11 | 1 | 0.7698 | True |
| 2 | shared_protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 196 | 20 | 145 | 1.0164 | False |
| 2 | shared_protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 500 | 20 | 122 | 1.0611 | False |
| 3 | shared_core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 124 | 11 | 500 | 1.3661 | False |
| 3 | shared_core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 356 | 11 | 13 | 1.5469 | False |
| 3 | shared_protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 196 | 20 | 85 | 1.3328 | False |
| 3 | shared_protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 500 | 20 | 223 | 1.2334 | True |
| 4 | shared_core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 124 | 11 | 500 | 0.9262 | False |
| 4 | shared_core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 356 | 11 | 500 | 0.8125 | True |
| 4 | shared_protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 196 | 20 | 500 | 0.8699 | False |
| 4 | shared_protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 500 | 20 | 500 | 0.8752 | False |
| 5 | shared_core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 124 | 11 | 500 | 0.8427 | False |
| 5 | shared_core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 356 | 11 | 500 | 0.7672 | True |
| 5 | shared_protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 196 | 20 | 160 | 1.1011 | False |
| 5 | shared_protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 500 | 20 | 118 | 1.1312 | False |

## Selected candidate by fold

Selected candidates: fold 1: shared_core_hidden16_8, fold 2: shared_core_hidden16_8, fold 3: shared_protocol_hidden16_8, fold 4: shared_core_hidden16_8, fold 5: shared_core_hidden16_8.

| fold_number | selected_candidate_id | selected_feature_set | selected_hidden_layers | transformed_input_dimension | best_validation_nll | weighted_test_nll | event_landmark_mae_expected_rul | event_landmark_mae_median_rul |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | shared_core_hidden16_8 | core_features | [16, 8] | 11 | 0.9640 | 1.6009 | 102.7440 | 146.9688 |
| 2 | shared_core_hidden16_8 | core_features | [16, 8] | 11 | 0.7698 | 1.5639 | 52.7283 | 47.9375 |
| 3 | shared_protocol_hidden16_8 | core_plus_protocol | [16, 8] | 20 | 1.2334 | 1.6237 | 22.1664 | 22.8467 |
| 4 | shared_core_hidden16_8 | core_features | [16, 8] | 11 | 0.8125 | 0.8516 | 48.3616 | 40.4583 |
| 5 | shared_core_hidden16_8 | core_features | [16, 8] | 11 | 0.7672 | 0.8668 | 23.2458 | 25.2976 |

### Selection frequency

| candidate_id | feature_set | folds selected |
| --- | --- | --- |
| shared_core_hidden16_8 | core_features | 4 |
| shared_protocol_hidden16_8 | core_plus_protocol | 1 |

Protocol feature sets were selected in 1 of 5 folds.
That is validation-based evidence that protocol features were considered and
selected in those folds; it is not evidence that the test data influenced
selection.

### Validation architecture summary

| candidate_id | feature_set | best_validation_nll | validation_nll_sample_sd | transformed_input_dimension | hidden_layers |
| --- | --- | --- | --- | --- | --- |
| shared_core_hidden16_8 | core_features | 0.9721 | 0.3312 | 11 | [16, 8] |
| shared_protocol_hidden8 | core_plus_protocol | 1.0678 | 0.1699 | 20 | [8] |
| shared_core_hidden8 | core_features | 1.0795 | 0.2045 | 11 | [8] |
| shared_protocol_hidden16_8 | core_plus_protocol | 1.0829 | 0.1318 | 20 | [16, 8] |

## Outer-test comparison: all batteries

The exact saved outer-test NLL for the previous neural model is taken from its
existing fold-metrics artifact. The exact baseline NLL is taken from the
existing model-comparison artifact. RUL and known-status Brier values below
are recomputed from the supplied OOF predictions using the existing evaluation
definitions.

| model | metric | fold mean | fold sample SD |
| --- | --- | --- | --- |
| Shared-risk neural | weighted_test_nll | 1.3014 | 0.4042 |
| Shared-risk neural | event_landmark_expected_rul_mae | 49.8492 | 32.7202 |
| Shared-risk neural | event_landmark_expected_rul_bias | 47.7630 | 35.0026 |
| Shared-risk neural | event_landmark_median_rul_mae | 56.7018 | 51.5295 |
| Shared-risk neural | event_landmark_median_rul_bias | 48.5472 | 60.0543 |
| Previous selected neural | weighted_test_nll | 1.5368 | 0.5961 |
| Previous selected neural | event_landmark_expected_rul_mae | 43.5347 | 49.8471 |
| Previous selected neural | event_landmark_expected_rul_bias | 41.9240 | 50.6684 |
| Previous selected neural | event_landmark_median_rul_mae | 41.7011 | 55.1974 |
| Previous selected neural | event_landmark_median_rul_bias | 35.3591 | 57.9667 |
| Linear hazard baseline | weighted_test_nll | 1.9499 | 0.0964 |
| Linear hazard baseline | event_landmark_expected_rul_mae | 17.3758 | 4.6949 |
| Linear hazard baseline | event_landmark_expected_rul_bias | -0.9291 | 13.8852 |
| Linear hazard baseline | event_landmark_median_rul_mae | 15.6963 | 6.8772 |
| Linear hazard baseline | event_landmark_median_rul_bias | -6.2648 | 11.4197 |
| Nonparametric baseline | weighted_test_nll | 1.3983 | 0.4434 |
| Nonparametric baseline | event_landmark_expected_rul_mae | 81.9138 | 10.6918 |
| Nonparametric baseline | event_landmark_expected_rul_bias | 81.8813 | 10.7137 |
| Nonparametric baseline | event_landmark_median_rul_mae | 81.3175 | 45.3011 |
| Nonparametric baseline | event_landmark_median_rul_bias | 80.2509 | 46.4453 |

### Known-status horizon Brier scores

| model | horizon | fold mean | fold sample SD |
| --- | --- | --- | --- |
| Shared-risk neural | 10 | 0.1352 | 0.0781 |
| Shared-risk neural | 20 | 0.1831 | 0.0680 |
| Shared-risk neural | 50 | 0.2135 | 0.1212 |
| Shared-risk neural | 100 | 0.1761 | 0.1420 |
| Shared-risk neural | 200 | 0.1146 | 0.1293 |
| Previous selected neural | 10 | 0.1492 | 0.1045 |
| Previous selected neural | 20 | 0.2070 | 0.0905 |
| Previous selected neural | 50 | 0.2677 | 0.1733 |
| Previous selected neural | 100 | 0.2351 | 0.2282 |
| Previous selected neural | 200 | 0.0809 | 0.1769 |
| Linear hazard baseline | 10 | 0.2008 | 0.0743 |
| Linear hazard baseline | 20 | 0.2888 | 0.0976 |
| Linear hazard baseline | 50 | 0.3234 | 0.0634 |
| Linear hazard baseline | 100 | 0.1363 | 0.0805 |
| Linear hazard baseline | 200 | 0.0000 | 0.0000 |
| Nonparametric baseline | 10 | 0.1618 | 0.0850 |
| Nonparametric baseline | 20 | 0.2317 | 0.0821 |
| Nonparametric baseline | 50 | 0.2787 | 0.0155 |
| Nonparametric baseline | 100 | 0.2186 | 0.0322 |
| Nonparametric baseline | 200 | 0.1598 | 0.0610 |

## Sensitivity: excluding software-crash batteries

| model | metric | fold mean | fold sample SD |
| --- | --- | --- | --- |
| Shared-risk neural | weighted_test_nll | n/a | n/a |
| Shared-risk neural | event_landmark_expected_rul_mae | 50.5834 | 41.0650 |
| Shared-risk neural | event_landmark_expected_rul_bias | 48.3685 | 43.1863 |
| Shared-risk neural | event_landmark_median_rul_mae | 59.4476 | 57.0455 |
| Shared-risk neural | event_landmark_median_rul_bias | 50.9930 | 65.6537 |
| Previous selected neural | weighted_test_nll | n/a | n/a |
| Previous selected neural | event_landmark_expected_rul_mae | 40.5021 | 45.3636 |
| Previous selected neural | event_landmark_expected_rul_bias | 38.5625 | 46.2583 |
| Previous selected neural | event_landmark_median_rul_mae | 42.1553 | 58.7788 |
| Previous selected neural | event_landmark_median_rul_bias | 35.1383 | 60.9937 |
| Linear hazard baseline | weighted_test_nll | n/a | n/a |
| Linear hazard baseline | event_landmark_expected_rul_mae | 15.1008 | 6.7772 |
| Linear hazard baseline | event_landmark_expected_rul_bias | -3.5743 | 10.5191 |
| Linear hazard baseline | event_landmark_median_rul_mae | 14.5671 | 7.8612 |
| Linear hazard baseline | event_landmark_median_rul_bias | -9.0690 | 8.2038 |
| Nonparametric baseline | weighted_test_nll | n/a | n/a |
| Nonparametric baseline | event_landmark_expected_rul_mae | 79.8596 | 8.7444 |
| Nonparametric baseline | event_landmark_expected_rul_bias | 79.8272 | 8.7616 |
| Nonparametric baseline | event_landmark_median_rul_mae | 79.2634 | 46.1269 |
| Nonparametric baseline | event_landmark_median_rul_bias | 78.1967 | 47.1932 |

### Known-status horizon Brier scores excluding software crashes

| model | horizon | fold mean | fold sample SD |
| --- | --- | --- | --- |
| Shared-risk neural | 10 | 0.1057 | 0.0402 |
| Shared-risk neural | 20 | 0.1683 | 0.1041 |
| Shared-risk neural | 50 | 0.2242 | 0.1798 |
| Shared-risk neural | 100 | 0.1989 | 0.1566 |
| Shared-risk neural | 200 | 0.1196 | 0.1378 |
| Previous selected neural | 10 | 0.1092 | 0.0511 |
| Previous selected neural | 20 | 0.1925 | 0.0813 |
| Previous selected neural | 50 | 0.2766 | 0.1739 |
| Previous selected neural | 100 | 0.2547 | 0.2177 |
| Previous selected neural | 200 | 0.0592 | 0.1284 |
| Linear hazard baseline | 10 | 0.1884 | 0.0411 |
| Linear hazard baseline | 20 | 0.3083 | 0.0899 |
| Linear hazard baseline | 50 | 0.3753 | 0.0326 |
| Linear hazard baseline | 100 | 0.1882 | 0.1380 |
| Linear hazard baseline | 200 | 0.0000 | 0.0000 |
| Nonparametric baseline | 10 | 0.1047 | 0.0238 |
| Nonparametric baseline | 20 | 0.1912 | 0.0484 |
| Nonparametric baseline | 50 | 0.2662 | 0.0088 |
| Nonparametric baseline | 100 | 0.2286 | 0.0284 |
| Nonparametric baseline | 200 | 0.1598 | 0.0610 |

The existing saved comparison exposes exact full-fold NLL, not a reconstructable
20-interval NLL after removing crash rows. Therefore excluding-crash NLL is
reported as unavailable; the RUL and known-status Brier sensitivity metrics
remain available.

## Saturation and predicted-EOL trajectory stability

| model | prediction | saturated_row_count | row_count | saturated_fraction |
| --- | --- | --- | --- | --- |
| shared_risk_selected_neural | predicted_median_rul | 112 | 368 | 0.3043 |
| shared_risk_selected_neural | predicted_restricted_expected_rul | 0 | 368 | 0.0000 |
| previous_selected_neural | predicted_median_rul | 55 | 368 | 0.1495 |
| previous_selected_neural | predicted_restricted_expected_rul | 0 | 368 | 0.0000 |
| linear_discrete_hazard | predicted_median_rul | 0 | 368 | 0.0000 |
| linear_discrete_hazard | predicted_restricted_expected_rul | 0 | 368 | 0.0000 |
| nonparametric_discrete_hazard | predicted_median_rul | 66 | 368 | 0.1793 |
| nonparametric_discrete_hazard | predicted_restricted_expected_rul | 0 | 368 | 0.0000 |

| model | mean_expected_eol_std | mean_expected_eol_range | mean_median_eol_std | mean_median_eol_range | mean_rul_decrease_fraction |
| --- | --- | --- | --- | --- | --- |
| previous_selected_neural | 25.3716 | 78.3058 | 28.7922 | 90.4444 | 0.3686 |
| shared_risk_selected_neural | 23.4506 | 78.5763 | 30.1025 | 93.5926 | 0.3778 |

Saturation counts are predictions at the configured 200-cycle ceiling, not
evidence of a true 200-cycle lifetime. Predicted-EOL stability is a post-hoc
trajectory diagnostic: lower standard deviation/range indicates less movement
of the predicted EOL across landmarks, but does not establish calibration.

## Fold-4 and battery diagnostics

Fold-4 event-landmark predictions for the selected shared-risk model:

| battery_id | prediction_cycle | remaining_observed_duration | predicted_restricted_expected_rul | predicted_median_rul |
| --- | --- | --- | --- | --- |
| B0045 | 5 | 16 | 13.4267 | 10 |
| B0045 | 10 | 11 | 28.8131 | 20 |
| B0045 | 15 | 6 | 35.7759 | 30 |
| B0045 | 19 | 2 | 20.9807 | 20 |
| B0051 | 7 | 7 | 21.3919 | 20 |
| B0051 | 12 | 2 | 107.3257 | 80 |
| B0051 | 13 | 1 | 119.5948 | 110 |

### B0045 and B0051 post-hoc metrics

| model | battery_id | event_observed | expected_rul_mae | expected_rul_bias | median_rul_mae | median_rul_bias | predicted_eol_expected_range | predicted_eol_median_range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shared-risk neural | B0045 | True | 17.2857 | 15.9991 | 14.2500 | 11.2500 | 32.3492 | 30.0000 |
| Shared-risk neural | B0051 | True | 79.4375 | 79.4375 | 66.6667 | 66.6667 | 104.2029 | 96.0000 |
| Previous selected neural | B0045 | True | 120.6386 | 120.0829 | 146.7500 | 143.7500 | 172.1044 | 204.0000 |
| Previous selected neural | B0051 | True | 143.3258 | 143.3258 | 133.3333 | 133.3333 | 161.4520 | 196.0000 |

Largest battery contributions to weighted event expected-RUL absolute error:
Shared-risk neural: B0006 (115.41), B0018 (90.08), B0046 (87.48); Previous selected neural: B0051 (143.33), B0045 (120.64), B0006 (48.24); Linear hazard baseline: B0007 (38.29), B0005 (29.55), B0049 (24.41); Nonparametric baseline: B0051 (98.68), B0049 (97.32), B0048 (96.56)

These battery and fold diagnostics are post-hoc only. B0045 and B0051 are
shown separately because they can materially move the neural conclusions.

## Requested conclusions

- Shared-risk candidates were selected using validation data only: **yes**.
- Protocol features helped validation selection: **True**; they were selected in 1/5 folds.
- Protocol features helped generalization: **not established**; the shared-risk feature set was selected in 1/5 folds, and the aggregate RUL errors were not lower than the previous neural model.
- Shared-risk neural test NLL improved over the previous selected neural model: **True** by fold mean (1.3014 versus 1.5368).
- Shared-risk neural test NLL improved over the linear baseline: **True** by fold mean (1.3014 versus 1.9499).
- RUL error improved over the previous neural model: **False**; expected-RUL MAE was 49.8492 versus 43.5347, and median-RUL MAE was 56.7018 versus 41.7011.
- Improvement is consistent across folds: **no global claim**; fold winners were fold 1: Nonparametric baseline, fold 2: Nonparametric baseline, fold 3: Previous selected neural, fold 4: Shared-risk neural, fold 5: Previous selected neural.
- The neural model now beats the linear baseline: **not established** unless both NLL and RUL metrics improve consistently; the tables show the exact trade-off.
- The smaller network helped: **not established**; hidden-8 was selected in 0/5 folds, while hidden-16-to-8 was selected in 5/5 folds.
- Conclusions remain unstable because only 27 batteries and 10 event batteries are available: **yes**.

## Plots

![Validation NLL](images/ml_shared_risk_neural_survival/validation_nll_by_candidate_and_fold.png)

![Selected candidate](images/ml_shared_risk_neural_survival/selected_candidate_by_fold.png)

![Outer-test NLL](images/ml_shared_risk_neural_survival/outer_test_nll_comparison.png)

![Event RUL MAE](images/ml_shared_risk_neural_survival/event_expected_rul_mae_comparison.png)

![Horizon Brier](images/ml_shared_risk_neural_survival/horizon_brier_comparison.png)

![Fold 4 RUL](images/ml_shared_risk_neural_survival/fold4_predicted_vs_actual_rul.png)

![B0045 and B0051](images/ml_shared_risk_neural_survival/protocol_vs_previous_b0045_b0051.png)


## Shared-risk structure and scalar-risk diagnostic

Each fitted model uses an MLP encoder followed by a bias-free scalar risk
head. Its 20 final hazard logits are `baseline_logit[j] + scalar_risk_score`;
the baseline logits were initialized independently in each fold from weighted,
training-only nonparametric interval hazards and remained trainable. Thus a
higher scalar score increases every interval hazard, while preserving a single
shared ordering of risk across time intervals.

The scalar risk rose from the first to final available landmark in
7/10 event batteries. This is descriptive post-hoc trajectory evidence, not
a selection criterion or a calibration claim.

![Parameter count](images/ml_shared_risk_neural_survival/parameter_count_comparison.png)

![Scalar risk trajectories](images/ml_shared_risk_neural_survival/scalar_risk_score_through_cycles.png)
