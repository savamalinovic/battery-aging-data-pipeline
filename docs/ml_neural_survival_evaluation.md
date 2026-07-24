# Exploratory neural survival OOF evaluation

## What is being evaluated

An out-of-fold (OOF) prediction is produced for a battery only by the outer-fold model that did not use that battery for training, scaler fitting, validation, or early stopping. These graphs are therefore honest grouped test predictions for the existing experiment rather than fitted values from a model that saw the same battery.

The validated one-to-one join contains **368 landmarks from 27 batteries**. Targets and predictions were joined only on `battery_id` and `prediction_cycle`; missing or duplicate rows are rejected.

All metrics remain **exploratory**. No model was retrained, and no dashboard or AWS code was changed.

## Event-battery metrics: all event batteries

RUL errors are prediction minus observed RUL, so positive bias means the model predicts too many remaining cycles. Predicted-EOL standard deviation and range measure how stable the implied EOL cycle is over successive landmarks. Standard deviations use the population definition (`ddof=0`). `rul_decrease_fraction` is the fraction of successive expected/median RUL predictions that strictly decrease as prediction cycle increases. The legacy `trajectory_consistency_fraction` column is an identical backward-compatible alias; neither is a general trajectory guarantee or a predicted-EOL stability measure.

| battery_id | fold_number | termination_type | expected_rul_mae | median_rul_mae | expected_rul_bias | median_rul_bias | predicted_eol_expected_std | predicted_eol_expected_range | predicted_eol_median_std | predicted_eol_median_range | expected_rul_decrease_fraction | median_rul_decrease_fraction | rul_decrease_fraction | trajectory_consistency_fraction | landmark_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | 5 | capacity_threshold | 20.9481 | 25.0000 | 14.3499 | -9.5714 | 22.8375 | 84.1331 | 27.1742 | 90.0000 | 0.5500 | 0.1000 | 0.3250 | 0.3250 | 21 |
| B0006 | 1 | capacity_threshold | 63.2457 | 24.1667 | 63.2457 | 24.0000 | 5.4748 | 17.1827 | 16.7083 | 55.0000 | 0.6364 | 0.3636 | 0.5000 | 0.5000 | 12 |
| B0007 | 3 | capacity_threshold | 44.9213 | 50.7600 | 30.0149 | 19.1600 | 47.1744 | 164.3767 | 60.5123 | 209.0000 | 0.4167 | 0.2083 | 0.3125 | 0.3125 | 25 |
| B0018 | 1 | capacity_threshold | 32.4251 | 16.4375 | 32.4251 | -1.9375 | 15.8204 | 49.7196 | 18.8430 | 62.0000 | 0.7333 | 0.0667 | 0.4000 | 0.4000 | 16 |
| B0045 | 4 | capacity_threshold | 140.8497 | 163.7500 | 140.8497 | 163.7500 | 31.2282 | 78.7414 | 51.9152 | 124.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4 |
| B0046 | 2 | capacity_threshold | 8.3357 | 11.1250 | 4.7955 | -4.6250 | 9.4067 | 29.4207 | 12.1134 | 39.0000 | 0.7143 | 0.1429 | 0.4286 | 0.4286 | 8 |
| B0047 | 5 | capacity_threshold | 46.0534 | 23.5000 | 46.0534 | 23.5000 | 10.1526 | 25.6251 | 10.7510 | 28.0000 | 0.6000 | 0.2000 | 0.4000 | 0.4000 | 6 |
| B0048 | 3 | capacity_threshold | 12.4951 | 7.7778 | 8.2975 | -4.0000 | 12.6541 | 39.0060 | 9.0185 | 29.0000 | 0.5000 | 0.3750 | 0.4375 | 0.4375 | 9 |
| B0049 | 2 | software_crash | 21.0170 | 18.0000 | 21.0170 | 18.0000 | 0.2709 | 0.5417 | 1.0000 | 2.0000 | 1.0000 | 0.0000 | 0.5000 | 0.5000 | 2 |
| B0051 | 4 | software_crash | 152.2495 | 156.6667 | 152.2495 | 156.6667 | 51.4429 | 110.5474 | 59.1627 | 126.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3 |

## Event-battery metrics: excluding software-crash termination

| battery_id | fold_number | termination_type | expected_rul_mae | median_rul_mae | expected_rul_bias | median_rul_bias | predicted_eol_expected_std | predicted_eol_expected_range | predicted_eol_median_std | predicted_eol_median_range | expected_rul_decrease_fraction | median_rul_decrease_fraction | rul_decrease_fraction | trajectory_consistency_fraction | landmark_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | 5 | capacity_threshold | 20.9481 | 25.0000 | 14.3499 | -9.5714 | 22.8375 | 84.1331 | 27.1742 | 90.0000 | 0.5500 | 0.1000 | 0.3250 | 0.3250 | 21 |
| B0006 | 1 | capacity_threshold | 63.2457 | 24.1667 | 63.2457 | 24.0000 | 5.4748 | 17.1827 | 16.7083 | 55.0000 | 0.6364 | 0.3636 | 0.5000 | 0.5000 | 12 |
| B0007 | 3 | capacity_threshold | 44.9213 | 50.7600 | 30.0149 | 19.1600 | 47.1744 | 164.3767 | 60.5123 | 209.0000 | 0.4167 | 0.2083 | 0.3125 | 0.3125 | 25 |
| B0018 | 1 | capacity_threshold | 32.4251 | 16.4375 | 32.4251 | -1.9375 | 15.8204 | 49.7196 | 18.8430 | 62.0000 | 0.7333 | 0.0667 | 0.4000 | 0.4000 | 16 |
| B0045 | 4 | capacity_threshold | 140.8497 | 163.7500 | 140.8497 | 163.7500 | 31.2282 | 78.7414 | 51.9152 | 124.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4 |
| B0046 | 2 | capacity_threshold | 8.3357 | 11.1250 | 4.7955 | -4.6250 | 9.4067 | 29.4207 | 12.1134 | 39.0000 | 0.7143 | 0.1429 | 0.4286 | 0.4286 | 8 |
| B0047 | 5 | capacity_threshold | 46.0534 | 23.5000 | 46.0534 | 23.5000 | 10.1526 | 25.6251 | 10.7510 | 28.0000 | 0.6000 | 0.2000 | 0.4000 | 0.4000 | 6 |
| B0048 | 3 | capacity_threshold | 12.4951 | 7.7778 | 8.2975 | -4.0000 | 12.6541 | 39.0060 | 9.0185 | 29.0000 | 0.5000 | 0.3750 | 0.4375 | 0.4375 | 9 |

## Censored-battery predicted-EOL stability and RUL decrease

Censored batteries have no known event time, so their actual EOL, RUL MAE, bias, and landmark RUL-error fields remain null. The model still produces expected and median predicted EOL cycles for every censored landmark. Their standard deviation and range below are the actual predicted-EOL stability diagnostics. The RUL decrease fractions are only monotonic-decrease diagnostics. Observed remaining follow-up is plotted as a **censoring lower bound**, never as actual RUL.

| battery_id | fold_number | termination_type | predicted_eol_expected_std | predicted_eol_expected_range | predicted_eol_median_std | predicted_eol_median_range | expected_rul_decrease_fraction | median_rul_decrease_fraction | rul_decrease_fraction | trajectory_consistency_fraction | landmark_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0025 | 5 | no_eol_stated | 5.7392 | 16.1777 | 7.8528 | 22.0000 | 0.8000 | 0.0000 | 0.4000 | 0.4000 | 6 |
| B0026 | 3 | no_eol_stated | 7.6546 | 25.1102 | 7.2265 | 22.0000 | 0.8000 | 0.2000 | 0.5000 | 0.5000 | 6 |
| B0027 | 1 | no_eol_stated | 6.4028 | 17.3979 | 7.8528 | 22.0000 | 0.8000 | 0.0000 | 0.4000 | 0.4000 | 6 |
| B0028 | 3 | no_eol_stated | 6.4425 | 17.6977 | 7.8528 | 22.0000 | 1.0000 | 0.0000 | 0.5000 | 0.5000 | 6 |
| B0029 | 2 | no_eol_stated | 13.8703 | 43.3760 | 11.2687 | 34.0000 | 0.2857 | 0.0000 | 0.1429 | 0.1429 | 8 |
| B0030 | 4 | no_eol_stated | 14.3660 | 44.0210 | 11.2687 | 34.0000 | 0.4286 | 0.0000 | 0.2143 | 0.2143 | 8 |
| B0031 | 1 | no_eol_stated | 21.3286 | 65.5882 | 41.8642 | 134.0000 | 0.4286 | 0.0000 | 0.2143 | 0.2143 | 8 |
| B0032 | 4 | no_eol_stated | 6.1877 | 16.4346 | 8.5941 | 25.0000 | 1.0000 | 0.2857 | 0.6429 | 0.6429 | 8 |
| B0033 | 2 | capacity_threshold | 57.9631 | 195.5980 | 58.3676 | 200.0000 | 0.3784 | 0.0000 | 0.1892 | 0.1892 | 38 |
| B0034 | 1 | capacity_threshold | 70.8120 | 238.1956 | 70.4368 | 245.0000 | 0.3947 | 0.0789 | 0.2368 | 0.2368 | 39 |
| B0036 | 4 | capacity_threshold | 74.1004 | 261.1364 | 82.9919 | 335.0000 | 0.4474 | 0.1053 | 0.2763 | 0.2763 | 39 |
| B0038 | 5 | capacity_threshold | 45.2257 | 137.9619 | 50.3891 | 161.0000 | 0.1250 | 0.0000 | 0.0625 | 0.0625 | 9 |
| B0040 | 1 | capacity_threshold | 32.6136 | 113.3190 | 51.3025 | 175.0000 | 0.6250 | 0.1250 | 0.3750 | 0.3750 | 9 |
| B0053 | 2 | capacity_threshold | 15.7987 | 48.9093 | 15.6696 | 49.0000 | 0.4000 | 0.0000 | 0.2000 | 0.2000 | 11 |
| B0054 | 2 | capacity_threshold | 31.8320 | 101.5091 | 32.8568 | 106.0000 | 0.3500 | 0.1000 | 0.2250 | 0.2250 | 21 |
| B0055 | 5 | capacity_threshold | 48.9869 | 161.0025 | 72.6533 | 225.0000 | 0.2105 | 0.0000 | 0.1053 | 0.1053 | 20 |
| B0056 | 3 | capacity_threshold | 54.6902 | 169.5728 | 52.3116 | 180.0000 | 0.2105 | 0.0526 | 0.1316 | 0.1316 | 20 |

## Known-status complete-case exploratory horizon metrics

At each horizon, an observed event within the horizon is positive; a row observed beyond the horizon is negative. A censored row ending at or before the horizon is unknown and excluded. `sample_weight` is renormalized over the known rows for weighted Brier score, binary log loss, and ROC AUC. These are **known-status complete-case exploratory metrics**. No IPCW or other censoring adjustment is applied, so the reported weighted Brier score is not a standard censoring-adjusted survival Brier score. Complete-case exclusion can change the evaluated battery mix by horizon. ROC AUC is null if only one target class is known.

| evaluation_group | evaluation_method | horizon_cycles | known_row_count | known_battery_count | positive_event_count | weighted_brier_score | weighted_binary_log_loss | weighted_roc_auc | metric_scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_batteries | known_status_complete_case | 10 | 321 | 27 | 26 | 0.1835 | 0.6315 | 0.5456 | exploratory |
| all_batteries | known_status_complete_case | 20 | 287 | 27 | 42 | 0.2722 | 0.8117 | 0.5527 | exploratory |
| all_batteries | known_status_complete_case | 50 | 220 | 16 | 74 | 0.3304 | 1.0349 | 0.5204 | exploratory |
| all_batteries | known_status_complete_case | 100 | 163 | 13 | 101 | 0.2564 | 0.8981 | 0.3341 | exploratory |
| all_batteries | known_status_complete_case | 200 | 106 | 10 | 106 | 0.0973 | 0.3147 |  | exploratory |
| excluding_software_crash | known_status_complete_case | 10 | 316 | 25 | 21 | 0.1247 | 0.4274 | 0.6117 | exploratory |
| excluding_software_crash | known_status_complete_case | 20 | 282 | 25 | 37 | 0.2605 | 0.7547 | 0.5214 | exploratory |
| excluding_software_crash | known_status_complete_case | 50 | 215 | 14 | 69 | 0.3269 | 1.0090 | 0.5287 | exploratory |
| excluding_software_crash | known_status_complete_case | 100 | 158 | 11 | 96 | 0.2409 | 0.8573 | 0.3143 | exploratory |
| excluding_software_crash | known_status_complete_case | 200 | 101 | 8 | 101 | 0.0465 | 0.1555 |  | exploratory |

## All-battery versus no-crash sensitivity

RUL summaries below use event landmarks only with equal total weight per battery. Mean horizon Brier is the unweighted mean of the five known-status complete-case exploratory horizon Brier scores, not an IPCW survival Brier score.

| evaluation_group | battery_count | event_battery_count | expected_rul_mae | median_rul_mae | expected_rul_bias | median_rul_bias | mean_horizon_brier_score | mean_rul_decrease_fraction | mean_trajectory_consistency | metric_scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_batteries | 27 | 10 | 54.2541 | 49.7184 | 51.3298 | 38.4943 | 0.2280 | 0.3007 | 0.3007 | exploratory |
| excluding_software_crash | 25 | 8 | 46.1593 | 40.3146 | 42.5040 | 26.2845 | 0.1999 | 0.3048 | 0.3048 | exploratory |

### Why B0051 matters

B0051 has expected-RUL MAE 152.25 cycles and median-RUL MAE 156.67 cycles. Each event battery has approximately equal total landmark weight, so B0051 contributes about one tenth of the all-event aggregate and one half of its fold's two-event-battery RUL evaluation. Its large errors therefore move both the aggregate and fold results substantially.

## Fold variability

| fold_number | metric_scope | weighted_test_nll | event_landmark_mae_expected_rul | event_landmark_mae_median_rul | best_epoch | best_validation_loss | train_battery_count | validation_battery_count | test_battery_count | train_event_battery_count | validation_event_battery_count | test_event_battery_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | exploratory | 1.7342 | 47.8354 | 20.3021 | 273 | 0.9220 | 16 | 5 | 6 | 6 | 2 | 2 |
| 2 | exploratory | 2.6667 | 14.6764 | 14.5625 | 112 | 1.2800 | 16 | 5 | 6 | 6 | 2 | 2 |
| 3 | exploratory | 1.1976 | 28.7082 | 29.2689 | 500 | 0.9762 | 17 | 5 | 5 | 6 | 2 | 2 |
| 4 | exploratory | 1.6645 | 146.5496 | 160.2083 | 500 | 0.8643 | 17 | 5 | 5 | 6 | 2 | 2 |
| 5 | exploratory | 1.0998 | 33.5008 | 24.2500 | 462 | 1.3691 | 17 | 5 | 5 | 6 | 2 | 2 |

Only two event batteries occur in each outer test fold. Which two are held out can dominate the fold's RUL error, so dispersion between folds matters more than a single average. A mean can conceal a fold such as the one containing B0051.

## Correlated landmarks

The 368 rows are not 368 independent experiments. Landmarks from the same battery share the same physical cell, history, event/censor boundary, and model fold. The weights prevent long trajectories from dominating solely by row count, but weighting does not make repeated landmarks statistically independent. Battery-level sample size—27 batteries and 10 events—remains the relevant evidence limit.

## Aggregate plots

### Predicted Vs Actual Event Rul

![Predicted Vs Actual Event Rul](images/ml_neural_survival/predicted_vs_actual_event_rul.png)

### Absolute Error By Battery

![Absolute Error By Battery](images/ml_neural_survival/absolute_error_by_battery.png)

### Fold Metric Comparison

![Fold Metric Comparison](images/ml_neural_survival/fold_metric_comparison.png)

### Horizon Brier Score

![Horizon Brier Score](images/ml_neural_survival/horizon_brier_score.png)

### Crash Group Sensitivity Comparison

![Crash Group Sensitivity Comparison](images/ml_neural_survival/crash_group_sensitivity_comparison.png)

## Per-battery trajectory plots

Generated **27** deterministic trajectory plots under `images/ml_neural_survival/`: one for every event and censored battery.

| battery_id | event_observed | plot |
| --- | --- | --- |
| B0005 | yes | battery_b0005_event_trajectory.png |
| B0006 | yes | battery_b0006_event_trajectory.png |
| B0007 | yes | battery_b0007_event_trajectory.png |
| B0018 | yes | battery_b0018_event_trajectory.png |
| B0025 | no | battery_b0025_censored_trajectory.png |
| B0026 | no | battery_b0026_censored_trajectory.png |
| B0027 | no | battery_b0027_censored_trajectory.png |
| B0028 | no | battery_b0028_censored_trajectory.png |
| B0029 | no | battery_b0029_censored_trajectory.png |
| B0030 | no | battery_b0030_censored_trajectory.png |
| B0031 | no | battery_b0031_censored_trajectory.png |
| B0032 | no | battery_b0032_censored_trajectory.png |
| B0033 | no | battery_b0033_censored_trajectory.png |
| B0034 | no | battery_b0034_censored_trajectory.png |
| B0036 | no | battery_b0036_censored_trajectory.png |
| B0038 | no | battery_b0038_censored_trajectory.png |
| B0040 | no | battery_b0040_censored_trajectory.png |
| B0045 | yes | battery_b0045_event_trajectory.png |
| B0046 | yes | battery_b0046_event_trajectory.png |
| B0047 | yes | battery_b0047_event_trajectory.png |
| B0048 | yes | battery_b0048_event_trajectory.png |
| B0049 | yes | battery_b0049_event_trajectory.png |
| B0051 | yes | battery_b0051_event_trajectory.png |
| B0053 | no | battery_b0053_censored_trajectory.png |
| B0054 | no | battery_b0054_censored_trajectory.png |
| B0055 | no | battery_b0055_censored_trajectory.png |
| B0056 | no | battery_b0056_censored_trajectory.png |
