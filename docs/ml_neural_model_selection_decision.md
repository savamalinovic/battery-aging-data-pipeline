# Frozen neural survival model-selection decision

## Decision

The selected neural model family is the **shared-risk discrete-time neural
survival model** with temporal regularization **lambda = 0**. Its preferred
feature policy is **core causal battery-health features**, and its preferred
architecture is hidden layers **(16, 8)** in **PyTorch**.

The model's primary output is discrete-time hazard logits. From those logits,
the deterministic output contract derives a survival curve, expected restricted
RUL, median RUL, EOL probabilities at configured horizons, and a predicted EOL
cycle.

## Basis for selection

The shared-risk model is the selected neural family because it is the original
shared-risk experiment's validation-selected architecture policy and retained
the best aggregate outer-test NLL among the neural alternatives considered in
this controlled sequence. The temporal-consistency variant selected a positive
regularization value in 3 of 5 folds, but worsened aggregate outer-test NLL and
both expected- and median-RUL MAE. Lambda-zero reproduction was exact in every
fold, so this decision freezes the original model rather than a numerically
different implementation.

This is deliberately not a decision to replace the neural network with the
linear baseline. The linear discrete-hazard model remains an important,
interpretable benchmark and must continue to be reported alongside the frozen
neural model.

## Scope and limits

The dataset contains only 27 eligible batteries and 10 observed events. All
neural survival results are therefore exploratory, not deployment-quality
evidence. Grouped outer folds, landmark correlations, and the small event count
make further model selection on the same held-out folds especially vulnerable
to optimistic reuse.

Accordingly, additional architecture, feature, or regularization tuning on
these outer-test folds is frozen. This decision does not alter the survival
target, eligibility policy, SOH processing, or health filtering.

## Next step

The next engineering step is a deterministic inference bundle for the frozen
model contract, not another model search. That bundle should load the saved
PyTorch model and preprocessing artifacts and reproduce the declared hazard,
survival, RUL, horizon-probability, and predicted-EOL outputs exactly.
