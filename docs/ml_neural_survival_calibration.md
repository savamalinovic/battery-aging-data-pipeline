# Validation-fitted neural-survival intercept policy

This post-hoc experiment adds one common intercept beta to frozen shared-risk logits. It does not retrain or modify the neural network, architecture, features, endpoint, landmarks, censoring, weights, or grouped folds.

## Policy and coefficients

Beta is fitted only on each outer fold's validation batteries. A successful fit is applied to the untouched outer-test batteries under the predeclared validation_fitted_intercept policy. This is not independent validation selection: beta optimized validation NLL on those same rows. Identity validation NLL is only a diagnostic reference; identity_fallback is used only if fitting fails or validation information is insufficient. Outer-test results evaluate the policy and never determine application.

| fold_number | fitted_beta | applied_beta | applied_calibration_policy | fallback_reason | identity_validation_nll | calibrated_validation_nll | identity_outer_test_nll | calibrated_outer_test_nll | optimizer_status |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.46540 | 0.46540 | validation_fitted_intercept | None | 0.96401 | 0.93878 | 1.60089 | 1.67256 | success_bisection |
| 2 | 0.60082 | 0.60082 | validation_fitted_intercept | None | 0.76980 | 0.72826 | 1.56388 | 2.03989 | success_bisection |
| 3 | 0.42531 | 0.42531 | validation_fitted_intercept | None | 1.23344 | 1.20988 | 1.62371 | 1.70156 | success_bisection |
| 4 | -0.05594 | -0.05594 | validation_fitted_intercept | None | 0.81246 | 0.81205 | 0.85159 | 0.85451 | success_bisection |
| 5 | -0.11793 | -0.11793 | validation_fitted_intercept | None | 0.76722 | 0.76556 | 0.86685 | 0.87301 | success_bisection |

## Landmark-weighted outer-test metrics

| Metric | Original | Calibrated | Calibrated q25 |
|---|---:|---:|---:|
| Weighted NLL | 1.3014 | 1.4283 | — |
| Expected RUL MAE | 49.8492 | 41.9203 | — |
| Expected RUL bias | 47.7630 | 36.7539 | — |
| Expected RUL median absolute error | 39.0188 | 41.4169 | — |
| Median RUL MAE | 56.7018 | 41.8477 | — |
| Median RUL bias | 48.5472 | 31.3376 | — |
| Median 200-cycle saturation | 0.2051 | 0.0964 | — |
| q25 RUL MAE | — | — | 16.7416 |
| q25 RUL bias | — | — | -4.6288 |
| q25 median absolute error | — | — | 13.5000 |

Expected MAE changes from 49.8492 to 41.9203; median MAE from 56.7018 to 41.8477; positive expected bias remains 36.7539. NLL changes from 1.3014 to 1.4283.

## Thresholds and Brier scores

| Threshold | Original expected | Calibrated expected | Calibrated q25 |
|---|---|---|---|
| +/-10 | 14.12 | 12.20 | 56.45 |
| +/-20 | 41.43 | 41.33 | 75.37 |
| +/-30 | 51.17 | 50.41 | 83.33 |
| +/-50 | 60.00 | 63.95 | 95.20 |

| Horizon | Original | Calibrated |
|---|---|---|
| 10.0000 | 0.1364 | 0.1503 |
| 20.0000 | 0.1880 | 0.2168 |
| 50.0000 | 0.2206 | 0.2259 |
| 100.0000 | 0.1850 | 0.1682 |
| 200.0000 | 0.1146 | 0.0732 |

The comparison artifact also reports equal-battery-weighted, fold-level, event-battery-level, and remaining-duration-band metrics (<=20, 21-50, 51-100, >100). Censored follow-up is never treated as actual RUL.

## Battery-level event results

| battery_id | actual_event_cycle | original_expected_event_cycle_error | calibrated_expected_event_cycle_error | calibrated_q25_event_cycle_error | original_expected_rul_mae | calibrated_expected_rul_mae | calibrated_q25_rul_mae | original_expected_rul_bias | calibrated_expected_rul_bias | calibrated_q25_rul_bias | number_of_landmarks | calibration_outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0005 | 106.00 | 34.53 | 39.17 | -12.90 | 34.53 | 39.17 | 14.52 | 34.53 | 39.17 | -12.90 | 21 | worsened |
| B0006 | 61.00 | 115.41 | 92.29 | -1.00 | 115.41 | 92.29 | 10.83 | 115.41 | 92.29 | -1.00 | 12 | improved |
| B0007 | 125.00 | -1.38 | -19.57 | -49.64 | 18.19 | 26.81 | 50.76 | -1.38 | -19.57 | -49.64 | 25 | worsened |
| B0018 | 78.00 | 90.08 | 64.01 | -16.31 | 90.08 | 64.01 | 18.81 | 90.08 | 64.01 | -16.31 | 16 | improved |
| B0045 | 21.00 | 16.00 | 16.83 | 1.25 | 17.29 | 18.02 | 4.75 | 16.00 | 16.83 | 1.25 | 4 | worsened |
| B0046 | 40.00 | 87.48 | 55.63 | 5.38 | 87.48 | 55.63 | 9.12 | 87.48 | 55.63 | 5.38 | 8 | improved |
| B0047 | 29.00 | 11.96 | 13.78 | -1.50 | 11.96 | 13.78 | 7.50 | 11.96 | 13.78 | -1.50 | 6 | worsened |
| B0048 | 45.00 | 26.14 | 10.41 | -9.56 | 26.14 | 14.50 | 13.11 | 26.14 | 10.41 | -9.56 | 9 | improved |
| B0049 | 10.00 | 17.98 | 13.29 | 8.00 | 17.98 | 13.29 | 8.00 | 17.98 | 13.29 | 8.00 | 2 | improved |
| B0051 | 14.00 | 79.44 | 81.69 | 30.00 | 79.44 | 81.69 | 30.00 | 79.44 | 81.69 | 30.00 | 3 | worsened |

Improved batteries: B0006, B0018, B0046, B0048, B0049. Worsened batteries: B0005, B0007, B0045, B0047, B0051. The three largest MAE reductions are B0046 (31.84 cycles), B0018 (26.07 cycles), B0006 (23.12 cycles); together they account for 83.2% of gross MAE reduction across improved batteries only.

## q25 and recommendation

q25 is the first modeled time cumulative event probability reaches 25%, equivalently survival <=75%. It is an event-time quantile, not a confidence interval, and is intentionally earlier than median RUL; an earlier warning is not automatically a more accurate RUL estimate. By its event-only metrics, q25 is useful as an optional conservative warning.

Original shared-risk remains the primary probabilistic survival model: calibration improves timing MAE/bias but worsens NLL and must be read with the Brier table. Calibrated expected RUL is an optional warning-timing trade-off, not a uniformly better bundle. Do not use outer-test results for another tuning round.

![Threshold accuracy](images/ml_neural_survival_calibration/within_threshold_before_after.png)
![Brier score](images/ml_neural_survival_calibration/brier_score_by_horizon.png)
![Battery error change](images/ml_neural_survival_calibration/battery_level_error_change.png)
![Fold NLL](images/ml_neural_survival_calibration/fold_nll_before_after.png)
