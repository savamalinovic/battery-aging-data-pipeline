# Exploratory neural survival grouped cross-validation

## Scope and interpretation

All performance values below are **exploratory metrics** from battery-grouped out-of-fold evaluation. No final all-data deployment model was trained, and no dashboard or AWS behavior was changed.

The dataset contains **368 landmarks but only 27 independent batteries** (10 event batteries and 17 censored batteries). The 368 landmarks are repeated observations within batteries; they are not 368 independent batteries or experiments.

## Fold assignments

Splits were stratified at battery level with seed 42. Every battery appears in exactly one outer test fold, each test fold contains exactly two event batteries, and train, validation, and test battery IDs are disjoint within every fold. The StandardScaler for each fold was fit only on that fold's inner-training batteries.

| fold | train batteries | validation batteries | test batteries |
| --- | --- | --- | --- |
| 1 | B0007, B0028, B0029, B0032, B0033, B0036, B0038, B0045, B0046, B0047, B0048, B0049, B0053, B0054, B0055, B0056 | B0005, B0025, B0026, B0030, B0051 | B0006, B0018, B0027, B0031, B0034, B0040 |
| 2 | B0005, B0006, B0007, B0025, B0027, B0031, B0032, B0034, B0036, B0038, B0040, B0045, B0047, B0048, B0055, B0056 | B0018, B0026, B0028, B0030, B0051 | B0029, B0033, B0046, B0049, B0053, B0054 |
| 3 | B0006, B0018, B0027, B0029, B0031, B0032, B0033, B0034, B0036, B0038, B0040, B0045, B0046, B0047, B0051, B0054, B0055 | B0005, B0025, B0030, B0049, B0053 | B0007, B0026, B0028, B0048, B0056 |
| 4 | B0006, B0007, B0018, B0025, B0026, B0027, B0028, B0029, B0033, B0034, B0040, B0046, B0047, B0049, B0053, B0054, B0055 | B0005, B0031, B0038, B0048, B0056 | B0030, B0032, B0036, B0045, B0051 |
| 5 | B0006, B0007, B0026, B0027, B0028, B0029, B0030, B0031, B0034, B0036, B0040, B0046, B0048, B0049, B0051, B0053, B0054 | B0018, B0032, B0033, B0045, B0056 | B0005, B0025, B0038, B0047, B0055 |

## Exploratory fold metrics

Weighted NLL and event-landmark MAE give each battery equal total influence through the landmark `sample_weight`. RUL MAE excludes censored landmarks because their true event times are unknown. Expected RUL is restricted to the 200-cycle modeled horizon, and predictions were not clipped to observed remaining duration.

| fold_number | metric_scope | weighted_test_nll | event_landmark_mae_expected_rul | event_landmark_mae_median_rul | best_epoch | best_validation_loss | train_battery_count | validation_battery_count | test_battery_count | train_event_battery_count | validation_event_battery_count | test_event_battery_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | exploratory | 1.7342 | 47.8354 | 20.3021 | 273 | 0.9220 | 16 | 5 | 6 | 6 | 2 | 2 |
| 2 | exploratory | 2.6667 | 14.6764 | 14.5625 | 112 | 1.2800 | 16 | 5 | 6 | 6 | 2 | 2 |
| 3 | exploratory | 1.1976 | 28.7082 | 29.2689 | 500 | 0.9762 | 17 | 5 | 5 | 6 | 2 | 2 |
| 4 | exploratory | 1.6645 | 146.5496 | 160.2083 | 500 | 0.8643 | 17 | 5 | 5 | 6 | 2 | 2 |
| 5 | exploratory | 1.0998 | 33.5008 | 24.2500 | 462 | 1.3691 | 17 | 5 | 5 | 6 | 2 | 2 |

## Exploratory aggregate mean and standard deviation

| exploratory metric | mean | sample standard deviation |
| --- | --- | --- |
| weighted_test_nll | 1.6726 | 0.6216 |
| event_landmark_mae_expected_rul | 54.2541 | 52.9371 |
| event_landmark_mae_median_rul | 49.7184 | 62.0002 |
| best_epoch | 369.4000 | 171.9267 |
| best_validation_loss | 1.0823 | 0.2268 |

The standard deviation is the sample standard deviation across the five outer folds. With only two event batteries per test fold, it should be read as instability across these particular held-out groups, not as a precise population uncertainty estimate.

## Training-history behavior

| fold | epochs run | best epoch | first train NLL | final train NLL | first validation NLL | best validation NLL | final validation NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 322 | 273 | 4.2305 | 0.8595 | 2.3769 | 0.9220 | 1.0004 |
| 2 | 162 | 112 | 4.4954 | 1.9014 | 2.2135 | 1.2800 | 1.3603 |
| 3 | 500 | 500 | 4.3676 | 0.6394 | 3.2057 | 0.9762 | 0.9762 |
| 4 | 500 | 500 | 4.0499 | 0.7516 | 3.8484 | 0.8643 | 0.8643 |
| 5 | 500 | 462 | 3.8885 | 0.6822 | 4.1925 | 1.3691 | 1.3769 |

Every epoch's full-batch weighted training and validation NLL is stored. Early stopping monitored weighted validation NLL with patience 50 and minimum improvement 0.0001; each checkpoint restores the lowest recorded validation-loss state before test prediction.

## Software-crash battery results

| battery | fold | event observed | landmarks | weighted expected-RUL MAE | weighted median-RUL MAE | mean predicted P(event by 200) |
| --- | --- | --- | --- | --- | --- | --- |
| B0049 | 2 | yes | 2 | 21.0170 | 18.0000 | 0.9999 |
| B0051 | 4 | yes | 3 | 152.2495 | 156.6667 | 0.2946 |

Software-crash termination was not treated as an event definition. These batteries entered evaluation with the independently audited `event_observed` label in the landmark dataset.

## Limitations

- The evidence base is 27 batteries and only 10 observed event batteries, despite 368 correlated landmark rows.
- Each outer test fold has only two event batteries, so RUL MAE can change sharply with the identities and trajectory lengths held out.
- Neural optimization and early stopping on small validation groups can select idiosyncratic epochs; fold dispersion is therefore substantively important.
- Expected RUL is restricted to 200 cycles and does not extrapolate the survival tail beyond the model horizon.
- Median RUL is quantized to 10-cycle interval boundaries and returns 200 when modeled survival never falls to 0.5.
- This experiment does not establish calibration, external generalization, clinical/operational utility, or production readiness. It should be compared with simpler grouped survival baselines on additional batteries before deployment decisions.

## Reproducibility and artifacts

- Python, NumPy, and PyTorch seed: `42`.
- Optimizer: `AdamW` (`learning_rate=0.001`, `weight_decay=0.001`).
- Full-batch maximum: 500 epochs; deterministic CPU operations were requested where supported.
- Five fold checkpoints and five training-only scalers are under `models/neural_survival/`.
- OOF predictions, fold metrics, and per-epoch histories are under `data/ml/`.
