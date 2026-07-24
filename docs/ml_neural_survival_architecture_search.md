# Exploratory neural survival architecture search

## Scope and leakage controls

This is a controlled exploratory model-selection experiment. The survival target, cohort, landmark dataset, production pipeline, dashboard, and AWS code were not changed.

Within each outer fold, the scaler was fit only on training batteries; every candidate was trained only on training batteries; early stopping and candidate selection used only validation batteries. Outer-test batteries were first evaluated after the candidate had been selected. No test metric was computed for a non-selected candidate, and test results were never used to choose an architecture, epoch, scaler, or hyperparameter.

**Warning:** only 27 batteries and 10 event batteries exist. The 368 landmarks are correlated repeated observations, not independent experiments.

**Warning:** architecture selection is unstable with validation sets of only five batteries. The selected architecture can change because of a few battery trajectories and should not be treated as production-ready.

## Fixed candidates

All candidates used AdamW, weight decay 0.001, full-batch training, at most 500 epochs, early-stopping patience 50, and deterministic seed 42. The output remained 20 discrete-hazard logits.

| candidate_id | hidden_layers | dropout | learning_rate | trainable_parameters |
| --- | --- | --- | --- | --- |
| linear_lr1e3 | [] | 0.000000 | 0.001000 | 240 |
| hidden8_lr1e3 | [8] | 0.000000 | 0.001000 | 276 |
| hidden8_dropout_lr1e3 | [8] | 0.200000 | 0.001000 | 276 |
| hidden16_8_lr1e3 | [16, 8] | 0.000000 | 0.001000 | 508 |
| hidden16_8_dropout_lr1e3 | [16, 8] | 0.200000 | 0.001000 | 508 |
| hidden16_8_dropout_lr3e4 | [16, 8] | 0.200000 | 0.000300 | 508 |
| hidden32_16_dropout_lr1e3 | [32, 16] | 0.200000 | 0.001000 | 1252 |

## Fixed grouped fold assignments

| fold | train batteries | validation batteries | test batteries |
| --- | --- | --- | --- |
| 1 | B0007, B0028, B0029, B0032, B0033, B0036, B0038, B0045, B0046, B0047, B0048, B0049, B0053, B0054, B0055, B0056 | B0005, B0025, B0026, B0030, B0051 | B0006, B0018, B0027, B0031, B0034, B0040 |
| 2 | B0005, B0006, B0007, B0025, B0027, B0031, B0032, B0034, B0036, B0038, B0040, B0045, B0047, B0048, B0055, B0056 | B0018, B0026, B0028, B0030, B0051 | B0029, B0033, B0046, B0049, B0053, B0054 |
| 3 | B0006, B0018, B0027, B0029, B0031, B0032, B0033, B0034, B0036, B0038, B0040, B0045, B0046, B0047, B0051, B0054, B0055 | B0005, B0025, B0030, B0049, B0053 | B0007, B0026, B0028, B0048, B0056 |
| 4 | B0006, B0007, B0018, B0025, B0026, B0027, B0028, B0029, B0033, B0034, B0040, B0046, B0047, B0049, B0053, B0054, B0055 | B0005, B0031, B0038, B0048, B0056 | B0030, B0032, B0036, B0045, B0051 |
| 5 | B0006, B0007, B0026, B0027, B0028, B0029, B0030, B0031, B0034, B0036, B0040, B0046, B0048, B0049, B0051, B0053, B0054 | B0018, B0032, B0033, B0045, B0056 | B0005, B0025, B0038, B0047, B0055 |

## Validation-only candidate results

| fold | candidate_id | random_seed | hidden_layers | dropout | learning_rate | parameters | best_epoch | best validation NLL | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | linear_lr1e3 | 42 | [] | 0.000000 | 0.001000 | 240 | 500 | 1.298442 | no |
| 1 | hidden8_lr1e3 | 42 | [8] | 0.000000 | 0.001000 | 276 | 211 | 0.763783 | no |
| 1 | hidden8_dropout_lr1e3 | 42 | [8] | 0.200000 | 0.001000 | 276 | 251 | 0.744051 | yes |
| 1 | hidden16_8_lr1e3 | 42 | [16, 8] | 0.000000 | 0.001000 | 508 | 499 | 0.944041 | no |
| 1 | hidden16_8_dropout_lr1e3 | 42 | [16, 8] | 0.200000 | 0.001000 | 508 | 273 | 0.922001 | no |
| 1 | hidden16_8_dropout_lr3e4 | 42 | [16, 8] | 0.200000 | 0.000300 | 508 | 500 | 1.346253 | no |
| 1 | hidden32_16_dropout_lr1e3 | 42 | [32, 16] | 0.200000 | 0.001000 | 1252 | 129 | 0.862730 | no |
| 2 | linear_lr1e3 | 42 | [] | 0.000000 | 0.001000 | 240 | 500 | 1.025601 | no |
| 2 | hidden8_lr1e3 | 42 | [8] | 0.000000 | 0.001000 | 276 | 198 | 0.650559 | yes |
| 2 | hidden8_dropout_lr1e3 | 42 | [8] | 0.200000 | 0.001000 | 276 | 219 | 0.656670 | no |
| 2 | hidden16_8_lr1e3 | 42 | [16, 8] | 0.000000 | 0.001000 | 508 | 110 | 1.299045 | no |
| 2 | hidden16_8_dropout_lr1e3 | 42 | [16, 8] | 0.200000 | 0.001000 | 508 | 112 | 1.279985 | no |
| 2 | hidden16_8_dropout_lr3e4 | 42 | [16, 8] | 0.200000 | 0.000300 | 508 | 340 | 1.321129 | no |
| 2 | hidden32_16_dropout_lr1e3 | 42 | [32, 16] | 0.200000 | 0.001000 | 1252 | 138 | 0.904572 | no |
| 3 | linear_lr1e3 | 42 | [] | 0.000000 | 0.001000 | 240 | 500 | 1.511344 | no |
| 3 | hidden8_lr1e3 | 42 | [8] | 0.000000 | 0.001000 | 276 | 253 | 1.194196 | no |
| 3 | hidden8_dropout_lr1e3 | 42 | [8] | 0.200000 | 0.001000 | 276 | 230 | 1.214289 | no |
| 3 | hidden16_8_lr1e3 | 42 | [16, 8] | 0.000000 | 0.001000 | 508 | 500 | 0.819780 | no |
| 3 | hidden16_8_dropout_lr1e3 | 42 | [16, 8] | 0.200000 | 0.001000 | 508 | 500 | 0.976190 | no |
| 3 | hidden16_8_dropout_lr3e4 | 42 | [16, 8] | 0.200000 | 0.000300 | 508 | 500 | 1.757163 | no |
| 3 | hidden32_16_dropout_lr1e3 | 42 | [32, 16] | 0.200000 | 0.001000 | 1252 | 219 | 0.700726 | yes |
| 4 | linear_lr1e3 | 42 | [] | 0.000000 | 0.001000 | 240 | 500 | 1.753398 | no |
| 4 | hidden8_lr1e3 | 42 | [8] | 0.000000 | 0.001000 | 276 | 500 | 0.977490 | no |
| 4 | hidden8_dropout_lr1e3 | 42 | [8] | 0.200000 | 0.001000 | 276 | 500 | 0.947180 | no |
| 4 | hidden16_8_lr1e3 | 42 | [16, 8] | 0.000000 | 0.001000 | 508 | 500 | 0.832305 | no |
| 4 | hidden16_8_dropout_lr1e3 | 42 | [16, 8] | 0.200000 | 0.001000 | 508 | 500 | 0.864284 | no |
| 4 | hidden16_8_dropout_lr3e4 | 42 | [16, 8] | 0.200000 | 0.000300 | 508 | 500 | 2.227621 | no |
| 4 | hidden32_16_dropout_lr1e3 | 42 | [32, 16] | 0.200000 | 0.001000 | 1252 | 500 | 0.737939 | yes |
| 5 | linear_lr1e3 | 42 | [] | 0.000000 | 0.001000 | 240 | 500 | 2.159229 | no |
| 5 | hidden8_lr1e3 | 42 | [8] | 0.000000 | 0.001000 | 276 | 500 | 1.468367 | no |
| 5 | hidden8_dropout_lr1e3 | 42 | [8] | 0.200000 | 0.001000 | 276 | 500 | 1.433717 | no |
| 5 | hidden16_8_lr1e3 | 42 | [16, 8] | 0.000000 | 0.001000 | 508 | 500 | 1.466413 | no |
| 5 | hidden16_8_dropout_lr1e3 | 42 | [16, 8] | 0.200000 | 0.001000 | 508 | 462 | 1.369058 | no |
| 5 | hidden16_8_dropout_lr3e4 | 42 | [16, 8] | 0.200000 | 0.000300 | 508 | 500 | 2.692407 | no |
| 5 | hidden32_16_dropout_lr1e3 | 42 | [32, 16] | 0.200000 | 0.001000 | 1252 | 500 | 1.055672 | yes |

Selection used the lowest best validation NLL. Values within 1e-8 of the minimum were tied and resolved in favor of fewer trainable parameters.

## Selected candidate and outer-test result by fold

| fold | selected candidate | best_epoch | best validation NLL | test NLL | event expected-RUL MAE | event median-RUL MAE |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | hidden8_dropout_lr1e3 | 251 | 0.744051 | 1.631577 | 31.461110 | 20.593750 |
| 2 | hidden8_lr1e3 | 198 | 0.650559 | 1.996104 | 17.116349 | 13.562500 |
| 3 | hidden32_16_dropout_lr1e3 | 219 | 0.700726 | 1.088491 | 22.058366 | 23.224444 |
| 4 | hidden32_16_dropout_lr1e3 | 500 | 0.737939 | 2.189331 | 131.982205 | 140.041667 |
| 5 | hidden32_16_dropout_lr1e3 | 500 | 1.055672 | 0.778689 | 15.055696 | 11.083333 |

Different folds selected different architectures. That is expected with these small validation groups; no single global architecture is inferred from the outer-test results.

## Selection frequency

| candidate_id | folds selected |
| --- | --- |
| linear_lr1e3 | 0 |
| hidden8_lr1e3 | 1 |
| hidden8_dropout_lr1e3 | 1 |
| hidden16_8_lr1e3 | 0 |
| hidden16_8_dropout_lr1e3 | 0 |
| hidden16_8_dropout_lr3e4 | 0 |
| hidden32_16_dropout_lr1e3 | 3 |

## Aggregate selected-model OOF results

- Battery-weighted OOF test NLL: 1.557357
- Event-landmark expected-RUL MAE: 43.534745 cycles
- Event-landmark median-RUL MAE: 41.701139 cycles

The RUL MAEs are the mean of the five fold values; each test fold contains exactly two event batteries. Expected RUL is restricted to the existing 200-cycle horizon.

## Comparison with the original 16 -> 8 model

| model | metric | fold mean | fold sample standard deviation |
| --- | --- | --- | --- |
| fold-selected architecture | weighted_test_nll | 1.536838 | 0.596123 |
| fold-selected architecture | event_landmark_mae_expected_rul | 43.534745 | 49.847137 |
| fold-selected architecture | event_landmark_mae_median_rul | 41.701139 | 55.197379 |
| fold-selected architecture | best_validation_nll | 0.777789 | 0.159743 |
| original 16 -> 8 model | weighted_test_nll | 1.672559 | 0.621648 |
| original 16 -> 8 model | event_landmark_mae_expected_rul | 54.254051 | 52.937093 |
| original 16 -> 8 model | event_landmark_mae_median_rul | 49.718361 | 62.000210 |
| original 16 -> 8 model | best_validation_loss | 1.082304 | 0.226824 |

The original comparison uses the pre-existing grouped OOF fold metrics. Fold means and sample standard deviations describe variability across these five particular held-out battery groups; they are not precise population uncertainty estimates.

## Interpretation

This experiment compares small architectures fairly inside each outer fold, but it does not identify a production model. With only five validation batteries per fold and ten event batteries in the entire cohort, architecture rankings and early-stopped epochs are expected to be unstable. More independent batteries and comparison with simpler survival baselines are needed before any deployment claim.

Selected checkpoints, training-only scalers, metadata, and histories are stored separately under `models/neural_survival_selected/`. The original model artifacts and original OOF predictions were not overwritten.
