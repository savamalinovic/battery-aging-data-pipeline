# Exploratory survival baseline comparison

## Scope and safeguards

This is an exploratory, leakage-safe out-of-fold comparison. It does not
change the target, cohort, landmark construction, health filtering, selected
neural results, dashboard, AWS code, or production pipeline. All models use
the exact grouped test-fold assignment returned by `make_grouped_folds()`.
The selected neural model is not retrained: its saved OOF predictions and
saved exact fold NLL are loaded unchanged.

The nonparametric model estimates weighted conditional 10-cycle hazards using
training landmarks only. Censored landmarks remain in each applicable risk
set but never enter event counts. The linear model uses the same 11 features,
`DiscreteTimeSurvivalMLP(hidden_layers=(), dropout=0)`, a scaler fit only on
training batteries, and validation-only early stopping.

**Censored follow-up is not actual RUL and is never used for censored-battery
MAE or bias.** Horizon Brier scores are known-status complete-case metrics:
rows censored at or before a horizon are excluded, so they are not
censoring-adjusted survival Brier scores.

Exact neural NLL is available only for complete saved test folds. The saved
neural OOF artifact has five cumulative horizons rather than all 20 interval
hazards, so an excluding-software-crash neural NLL cannot be reconstructed
without approximation and is intentionally not reported.

## Fold summary: all batteries

| Model | Metric | Fold mean | Fold sample SD |
|---|---|---:|---:|
| Nonparametric hazard | weighted_test_nll | 1.3983 | 0.4434 |
| Nonparametric hazard | event_landmark_expected_rul_mae | 81.9138 | 10.6918 |
| Nonparametric hazard | event_landmark_median_rul_mae | 81.3175 | 45.3011 |
| Nonparametric hazard | event_landmark_expected_rul_bias | 81.8813 | 10.7137 |
| Nonparametric hazard | event_landmark_median_rul_bias | 80.2509 | 46.4453 |
| Linear hazard | weighted_test_nll | 1.9499 | 0.0964 |
| Linear hazard | event_landmark_expected_rul_mae | 17.3758 | 4.6949 |
| Linear hazard | event_landmark_median_rul_mae | 15.6963 | 6.8772 |
| Linear hazard | event_landmark_expected_rul_bias | -0.9291 | 13.8852 |
| Linear hazard | event_landmark_median_rul_bias | -6.2648 | 11.4197 |
| Selected neural | weighted_test_nll | 1.5368 | 0.5961 |
| Selected neural | event_landmark_expected_rul_mae | 43.5347 | 49.8471 |
| Selected neural | event_landmark_median_rul_mae | 41.7011 | 55.1974 |
| Selected neural | event_landmark_expected_rul_bias | 41.9240 | 50.6684 |
| Selected neural | event_landmark_median_rul_bias | 35.3591 | 57.9667 |

### Known-status horizon Brier scores

| Model | Horizon | Fold mean | Fold sample SD |
|---|---:|---:|---:|
| Nonparametric hazard | 10 | 0.1618 | 0.0850 |
| Nonparametric hazard | 20 | 0.2317 | 0.0821 |
| Nonparametric hazard | 50 | 0.2787 | 0.0155 |
| Nonparametric hazard | 100 | 0.2186 | 0.0322 |
| Nonparametric hazard | 200 | 0.1598 | 0.0610 |
| Linear hazard | 10 | 0.2008 | 0.0743 |
| Linear hazard | 20 | 0.2888 | 0.0976 |
| Linear hazard | 50 | 0.3234 | 0.0634 |
| Linear hazard | 100 | 0.1363 | 0.0805 |
| Linear hazard | 200 | 0.0000 | 0.0000 |
| Selected neural | 10 | 0.1492 | 0.1045 |
| Selected neural | 20 | 0.2070 | 0.0905 |
| Selected neural | 50 | 0.2677 | 0.1733 |
| Selected neural | 100 | 0.2351 | 0.2282 |
| Selected neural | 200 | 0.0809 | 0.1769 |

## Sensitivity summary: excluding software-crash batteries

| Model | Metric | Fold mean | Fold sample SD |
|---|---|---:|---:|
| Nonparametric hazard | event_landmark_expected_rul_mae | 79.8596 | 8.7444 |
| Nonparametric hazard | event_landmark_median_rul_mae | 79.2634 | 46.1269 |
| Nonparametric hazard | event_landmark_expected_rul_bias | 79.8272 | 8.7616 |
| Nonparametric hazard | event_landmark_median_rul_bias | 78.1967 | 47.1932 |
| Linear hazard | event_landmark_expected_rul_mae | 15.1008 | 6.7772 |
| Linear hazard | event_landmark_median_rul_mae | 14.5671 | 7.8612 |
| Linear hazard | event_landmark_expected_rul_bias | -3.5743 | 10.5191 |
| Linear hazard | event_landmark_median_rul_bias | -9.0690 | 8.2038 |
| Selected neural | event_landmark_expected_rul_mae | 40.5021 | 45.3636 |
| Selected neural | event_landmark_median_rul_mae | 42.1553 | 58.7788 |
| Selected neural | event_landmark_expected_rul_bias | 38.5625 | 46.2583 |
| Selected neural | event_landmark_median_rul_bias | 35.1383 | 60.9937 |

### Known-status horizon Brier scores excluding software crashes

| Model | Horizon | Fold mean | Fold sample SD |
|---|---:|---:|---:|
| Nonparametric hazard | 10 | 0.1047 | 0.0238 |
| Nonparametric hazard | 20 | 0.1912 | 0.0484 |
| Nonparametric hazard | 50 | 0.2662 | 0.0088 |
| Nonparametric hazard | 100 | 0.2286 | 0.0284 |
| Nonparametric hazard | 200 | 0.1598 | 0.0610 |
| Linear hazard | 10 | 0.1884 | 0.0411 |
| Linear hazard | 20 | 0.3083 | 0.0899 |
| Linear hazard | 50 | 0.3753 | 0.0326 |
| Linear hazard | 100 | 0.1882 | 0.1380 |
| Linear hazard | 200 | 0.0000 | 0.0000 |
| Selected neural | 10 | 0.1092 | 0.0511 |
| Selected neural | 20 | 0.1925 | 0.0813 |
| Selected neural | 50 | 0.2766 | 0.1739 |
| Selected neural | 100 | 0.2547 | 0.2177 |
| Selected neural | 200 | 0.0592 | 0.1284 |

## Dominance diagnostics

Lowest exact test NLL by fold: fold 1: Nonparametric hazard, fold 2: Nonparametric hazard, fold 3: Selected neural, fold 4: Nonparametric hazard, fold 5: Selected neural.

Largest battery contributions to weighted expected-RUL absolute error
(model-specific weighted error sums): Nonparametric hazard: B0051 (98.68), B0049 (97.32), B0048 (96.56); Linear hazard: B0007 (38.29), B0005 (29.55), B0049 (24.41); Selected neural: B0051 (143.33), B0045 (120.64), B0006 (48.24).

The neural model does not beat both baselines consistently. Its fold-mean NLL
is lower than the linear baseline but higher than the nonparametric baseline,
and its event-RUL MAE is higher than the linear baseline. Fold 4 is especially
influential for the neural RUL conclusion: B0051 and B0045 are the two largest
neural expected-RUL error contributors and both are in fold 4. Neural RUL
performance is much closer to linear in folds 2 and 3 and is better in fold 5.

These small-fold results should not be read as proof of general superiority.
Fold variability, a few event batteries, and known-status complete-case
horizon evaluation can materially change rankings. Nothing here establishes
production readiness.

## Plots

![Fold NLL](images/ml_survival_baseline_comparison/fold_nll_by_model.png)

![Event RUL MAE](images/ml_survival_baseline_comparison/event_rul_mae_by_model.png)

![Predicted versus actual](images/ml_survival_baseline_comparison/predicted_vs_actual_event_rul_by_model.png)

![Horizon Brier](images/ml_survival_baseline_comparison/horizon_brier_score_by_model.png)
