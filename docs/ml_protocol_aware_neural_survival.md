# Exploratory protocol-aware neural survival experiment

## Scope and safeguards

This controlled experiment keeps the selected 80% early-baseline endpoint,
the two-of-next-three validation rule, cohort membership, event labels,
landmarks, sample weights, and existing grouped folds unchanged. It writes
new runtime artifacts under `data/ml/` and
`models/neural_survival_protocol_selected/`; existing neural, baseline,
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
| 1 | core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 276 | 11 | 251 | 0.7441 | True |
| 1 | core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 508 | 11 | 273 | 0.9220 | False |
| 1 | protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 348 | 20 | 500 | 0.9266 | False |
| 1 | protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 652 | 20 | 252 | 0.9922 | False |
| 2 | core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 276 | 11 | 219 | 0.6567 | True |
| 2 | core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 508 | 11 | 112 | 1.2800 | False |
| 2 | protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 348 | 20 | 291 | 0.8478 | False |
| 2 | protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 652 | 20 | 85 | 1.1871 | False |
| 3 | core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 276 | 11 | 230 | 1.2143 | False |
| 3 | core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 508 | 11 | 500 | 0.9762 | False |
| 3 | protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 348 | 20 | 500 | 1.0681 | False |
| 3 | protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 652 | 20 | 500 | 0.9600 | True |
| 4 | core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 276 | 11 | 500 | 0.9472 | False |
| 4 | core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 508 | 11 | 500 | 0.8643 | True |
| 4 | protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 348 | 20 | 500 | 1.0144 | False |
| 4 | protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 652 | 20 | 500 | 0.8892 | False |
| 5 | core_hidden8 | core_features | 42 | [8] | 0.2000 | 0.0010 | 276 | 11 | 500 | 1.4337 | False |
| 5 | core_hidden16_8 | core_features | 42 | [16, 8] | 0.2000 | 0.0010 | 508 | 11 | 462 | 1.3691 | False |
| 5 | protocol_hidden8 | core_plus_protocol | 42 | [8] | 0.2000 | 0.0010 | 348 | 20 | 500 | 1.5356 | False |
| 5 | protocol_hidden16_8 | core_plus_protocol | 42 | [16, 8] | 0.2000 | 0.0010 | 652 | 20 | 424 | 1.1984 | True |

## Selected candidate by fold

Selected candidates: fold 1: core_hidden8, fold 2: core_hidden8, fold 3: protocol_hidden16_8, fold 4: core_hidden16_8, fold 5: protocol_hidden16_8.

| fold_number | selected_candidate_id | selected_feature_set | selected_hidden_layers | transformed_input_dimension | best_validation_nll | weighted_test_nll | event_landmark_mae_expected_rul | event_landmark_mae_median_rul |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | core_hidden8 | core_features | [8] | 11 | 0.7441 | 1.6316 | 31.4611 | 20.5938 |
| 2 | core_hidden8 | core_features | [8] | 11 | 0.6567 | 1.9550 | 17.5310 | 13.5625 |
| 3 | protocol_hidden16_8 | core_plus_protocol | [16, 8] | 20 | 0.9600 | 1.0482 | 18.8744 | 20.6689 |
| 4 | core_hidden16_8 | core_features | [16, 8] | 11 | 0.8643 | 1.6645 | 146.5496 | 160.2083 |
| 5 | protocol_hidden16_8 | core_plus_protocol | [16, 8] | 20 | 1.1984 | 1.0567 | 20.9572 | 16.9881 |

### Selection frequency

| candidate_id | feature_set | folds selected |
| --- | --- | --- |
| core_hidden16_8 | core_features | 1 |
| core_hidden8 | core_features | 2 |
| protocol_hidden16_8 | core_plus_protocol | 2 |

Protocol-aware feature sets were selected in 2 of 5 folds.
That is validation-based evidence that protocol features were considered and
selected in those folds; it is not evidence that the test data influenced
selection.

### Validation architecture summary

| candidate_id | feature_set | best_validation_nll | validation_nll_sample_sd | transformed_input_dimension | hidden_layers |
| --- | --- | --- | --- | --- | --- |
| core_hidden8 | core_features | 0.9992 | 0.3241 | 11 | [8] |
| protocol_hidden16_8 | core_plus_protocol | 1.0454 | 0.1396 | 20 | [16, 8] |
| protocol_hidden8 | core_plus_protocol | 1.0785 | 0.2690 | 20 | [8] |
| core_hidden16_8 | core_features | 1.0823 | 0.2268 | 11 | [16, 8] |

## Outer-test comparison: all batteries

The exact saved outer-test NLL for the previous neural model is taken from its
existing fold-metrics artifact. The exact baseline NLL is taken from the
existing model-comparison artifact. RUL and known-status Brier values below
are recomputed from the supplied OOF predictions using the existing evaluation
definitions.

| model | metric | fold mean | fold sample SD |
| --- | --- | --- | --- |
| Protocol-aware neural | weighted_test_nll | 1.4712 | 0.4025 |
| Protocol-aware neural | event_landmark_expected_rul_mae | 47.0746 | 55.8776 |
| Protocol-aware neural | event_landmark_expected_rul_bias | 36.7325 | 63.3531 |
| Protocol-aware neural | event_landmark_median_rul_mae | 46.4043 | 63.6862 |
| Protocol-aware neural | event_landmark_median_rul_bias | 32.4671 | 72.8887 |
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
| Protocol-aware neural | 10 | 0.1539 | 0.0939 |
| Protocol-aware neural | 20 | 0.2295 | 0.1350 |
| Protocol-aware neural | 50 | 0.3268 | 0.1928 |
| Protocol-aware neural | 100 | 0.2206 | 0.2238 |
| Protocol-aware neural | 200 | 0.0913 | 0.2023 |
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
| Protocol-aware neural | weighted_test_nll | n/a | n/a |
| Protocol-aware neural | event_landmark_expected_rul_mae | 45.2632 | 53.8075 |
| Protocol-aware neural | event_landmark_expected_rul_bias | 34.6694 | 61.2861 |
| Protocol-aware neural | event_landmark_median_rul_mae | 46.2251 | 65.8662 |
| Protocol-aware neural | event_landmark_median_rul_bias | 31.9129 | 74.9485 |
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
| Protocol-aware neural | 10 | 0.1091 | 0.0311 |
| Protocol-aware neural | 20 | 0.2205 | 0.1056 |
| Protocol-aware neural | 50 | 0.3484 | 0.1887 |
| Protocol-aware neural | 100 | 0.2370 | 0.2099 |
| Protocol-aware neural | 200 | 0.0617 | 0.1360 |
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
| protocol_selected_neural | predicted_median_rul | 41 | 368 | 0.1114 |
| protocol_selected_neural | predicted_restricted_expected_rul | 0 | 368 | 0.0000 |
| previous_selected_neural | predicted_median_rul | 55 | 368 | 0.1495 |
| previous_selected_neural | predicted_restricted_expected_rul | 0 | 368 | 0.0000 |
| linear_discrete_hazard | predicted_median_rul | 0 | 368 | 0.0000 |
| linear_discrete_hazard | predicted_restricted_expected_rul | 0 | 368 | 0.0000 |
| nonparametric_discrete_hazard | predicted_median_rul | 66 | 368 | 0.1793 |
| nonparametric_discrete_hazard | predicted_restricted_expected_rul | 0 | 368 | 0.0000 |

| model | mean_expected_eol_std | mean_expected_eol_range | mean_median_eol_std | mean_median_eol_range | mean_rul_decrease_fraction |
| --- | --- | --- | --- | --- | --- |
| previous_selected_neural | 25.3716 | 78.3058 | 28.7922 | 90.4444 | 0.3686 |
| protocol_selected_neural | 23.6167 | 72.3519 | 26.3178 | 82.0370 | 0.3712 |

Saturation counts are predictions at the configured 200-cycle ceiling, not
evidence of a true 200-cycle lifetime. Predicted-EOL stability is a post-hoc
trajectory diagnostic: lower standard deviation/range indicates less movement
of the predicted EOL across landmarks, but does not establish calibration.

## Fold-4 and battery diagnostics

Fold-4 event-landmark predictions for the selected protocol-aware model:

| battery_id | prediction_cycle | remaining_observed_duration | predicted_restricted_expected_rul | predicted_median_rul |
| --- | --- | --- | --- | --- |
| B0045 | 5 | 16 | 104.1558 | 90 |
| B0045 | 10 | 11 | 158.4397 | 200 |
| B0045 | 15 | 6 | 166.9060 | 200 |
| B0045 | 19 | 2 | 168.8971 | 200 |
| B0051 | 7 | 7 | 86.5174 | 80 |
| B0051 | 12 | 2 | 189.1661 | 200 |
| B0051 | 13 | 1 | 191.0648 | 200 |

### B0045 and B0051 post-hoc metrics

| model | battery_id | event_observed | expected_rul_mae | expected_rul_bias | median_rul_mae | median_rul_bias | predicted_eol_expected_range | predicted_eol_median_range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Protocol-aware neural | B0045 | True | 140.8497 | 140.8497 | 163.7500 | 163.7500 | 78.7414 | 124.0000 |
| Protocol-aware neural | B0051 | True | 152.2495 | 152.2495 | 156.6667 | 156.6667 | 110.5474 | 126.0000 |
| Previous selected neural | B0045 | True | 120.6386 | 120.0829 | 146.7500 | 143.7500 | 172.1044 | 204.0000 |
| Previous selected neural | B0051 | True | 143.3258 | 143.3258 | 133.3333 | 133.3333 | 161.4520 | 196.0000 |

Largest battery contributions to weighted event expected-RUL absolute error:
Protocol-aware neural: B0051 (152.25), B0045 (140.85), B0006 (48.24); Previous selected neural: B0051 (143.33), B0045 (120.64), B0006 (48.24); Linear hazard baseline: B0007 (38.29), B0005 (29.55), B0049 (24.41); Nonparametric baseline: B0051 (98.68), B0049 (97.32), B0048 (96.56)

These battery and fold diagnostics are post-hoc only. B0045 and B0051 are
shown separately because they can materially move the neural conclusions.

## Requested conclusions

- Protocol-aware candidates were selected using validation data only: **yes**.
- Protocol features helped validation selection: **True**; they were selected in 2/5 folds.
- Protocol features helped generalization: **not established**; the protocol-aware feature set was selected in 2/5 folds, and the aggregate RUL errors were not lower than the previous neural model.
- Protocol-aware neural test NLL improved over the previous selected neural model: **True** by fold mean (1.4712 versus 1.5368).
- Protocol-aware neural test NLL improved over the linear baseline: **True** by fold mean (1.4712 versus 1.9499).
- RUL error improved over the previous neural model: **False**; expected-RUL MAE was 47.0746 versus 43.5347, and median-RUL MAE was 46.4043 versus 41.7011.
- Improvement is consistent across folds: **no global claim**; fold winners were fold 1: Nonparametric baseline, fold 2: Nonparametric baseline, fold 3: Protocol-aware neural, fold 4: Nonparametric baseline, fold 5: Previous selected neural.
- The neural model now beats the linear baseline: **not established** unless both NLL and RUL metrics improve consistently; the tables show the exact trade-off.
- The smaller network helped: **not established**; hidden-8 was selected in 2/5 folds, while hidden-16-to-8 was selected in 3/5 folds.
- Conclusions remain unstable because only 27 batteries and 10 event batteries are available: **yes**.

## Plots

![Validation NLL](images/ml_protocol_aware_neural_survival/validation_nll_by_candidate_and_fold.png)

![Selected candidate](images/ml_protocol_aware_neural_survival/selected_candidate_by_fold.png)

![Outer-test NLL](images/ml_protocol_aware_neural_survival/outer_test_nll_comparison.png)

![Event RUL MAE](images/ml_protocol_aware_neural_survival/event_expected_rul_mae_comparison.png)

![Horizon Brier](images/ml_protocol_aware_neural_survival/horizon_brier_comparison.png)

![Fold 4 RUL](images/ml_protocol_aware_neural_survival/fold4_predicted_vs_actual_rul.png)

![B0045 and B0051](images/ml_protocol_aware_neural_survival/protocol_vs_previous_b0045_b0051.png)
