# Exploratory neural survival architecture

## Scope

This module is the mathematical and architectural foundation for a future
PyTorch discrete-time survival experiment. It defines the network, time bins,
survival loss, and prediction conversions. It does **not** train a final model,
choose hyperparameters through cross-validation, or change the production
pipeline, dashboard, or AWS code.

The model will consume rows from
`data/ml/survival_landmark_dataset.parquet`. Those rows come from 27 independent
batteries: 10 event batteries and 17 right-censored batteries. The small number
of independent batteries, rather than the larger number of correlated landmark
rows, controls how much evidence is available.

## Inputs: why 11 values

Each prediction landmark has 11 numeric causal features:

1. cycles since model entry;
2. current discharge capacity;
3. early baseline capacity;
4. capacity relative to that baseline;
5. previous usable capacity;
6. trailing five-observation capacity mean;
7. trailing five-observation capacity standard deviation;
8. trailing five-observation capacity slope on the original cycle timeline;
9. trailing temperature mean;
10. trailing voltage-drop mean;
11. trailing discharge-duration mean.

These inputs describe the current state and recent measured trend using only
information available by the landmark. Battery ID and protocol metadata are not
model features, and future-derived SOH/EOL fields remain excluded.

## Network shape

The network is:

```text
11 inputs
  -> Linear(11, 16)
  -> ReLU
  -> Dropout(0.20)
  -> Linear(16, 8)
  -> ReLU
  -> Linear(8, 20)
  -> 20 raw logits
```

The hidden layers contain 16 and 8 neurons because this is intentionally a
small exploratory network. They give the model some ability to learn nonlinear
interactions without using a wide or deep architecture that would be especially
easy to overfit on 27 batteries.

ReLU replaces negative hidden activations with zero and leaves positive values
unchanged. This simple nonlinearity lets stacked linear layers represent curved
relationships. `Dropout(0.20)` randomly sets 20% of the first hidden layer's
activations to zero during training. It is a modest regularizer; dropout is
automatically disabled when the model is put in evaluation mode.

All linear weights use Kaiming initialization for ReLU networks and all biases
start at zero.

## Exact parameter count

The model has **508 trainable parameters**:

| Layer | Calculation | Parameters |
| --- | ---: | ---: |
| 11 to 16 | `11 × 16 + 16 biases` | 192 |
| 16 to 8 | `16 × 8 + 8 biases` | 136 |
| 8 to 20 | `8 × 20 + 20 biases` | 180 |
| **Total** |  | **508** |

## Why the output has 20 logits

Future time is divided into 20 intervals, each 10 original discharge cycles
wide:

```text
1–10, 11–20, 21–30, …, 191–200
```

A duration maps to `(duration - 1) // 10`. Thus durations 1 and 10 map to
output 0, duration 11 maps to output 1, and duration 200 maps to output 19.
Durations outside 1–200 are rejected because this model does not define their
likelihood.

Each output is a raw logit for one interval. The forward method deliberately
does not apply a sigmoid. The loss uses `logsigmoid(logit)` and
`logsigmoid(-logit)` directly, which is more numerically stable than first
constructing probabilities and then taking their logarithms. Sigmoid is used
only when predictions need human-interpretable hazard probabilities.

## Hazard and survival

The hazard for interval `k` means:

> the probability that the degradation-warning event occurs in interval `k`,
> conditional on the battery having survived every earlier interval.

Hazards are not cumulative probabilities. A survival curve is formed by
multiplying the probabilities of not experiencing the event:

```text
S(k) = (1 - hazard[0]) × ... × (1 - hazard[k])
```

The resulting survival probability cannot increase as the horizon advances.
Event probability by a modeled horizon is `1 - S(k)` at that interval
boundary.

## How event and censored rows enter the loss

For an observed event in interval `k`, the likelihood requires survival through
all intervals before `k` and an event in `k`. The negative log-likelihood is:

```text
-sum(log(1 - hazard[j])) for j < k
-log(hazard[k])
```

For censoring in interval `k`, no event time is asserted. The measurements only
show that the battery survived through that interval:

```text
-sum(log(1 - hazard[j])) for j <= k
```

This distinction is the central reason survival methods can use incomplete
trajectories without pretending that experiment termination is an event.
Optional landmark weights are supported. A weighted mean divides the weighted
loss sum by the sum of weights, so the existing per-battery landmark weights
retain their intended interpretation.

## Prediction summaries

- **Median RUL:** the first 10-cycle boundary at which survival is at most 0.5.
  If the curve never reaches 0.5, the helper returns the configured maximum
  horizon of 200 cycles.
- **Restricted expected RUL:** an interval-start discrete calculation,
  `10 × (1 + S(10) + S(20) + ... + S(190))`, through 200 cycles. Here
  `S(0) = 1` is implicit, and an event assigned to an interval occurs at that
  interval's ending boundary. The result is restricted because probability
  beyond 200 cycles is not modeled or extrapolated.
- **Event probability by horizon:** `1 - S(k)` at a requested modeled boundary
  such as 10, 20, 50, 100, or 200 cycles.

## Why results must remain exploratory

There are 368 landmark rows, but they come from only 27 batteries. Rows from
the same battery are strongly related and do not provide 368 independent
experiments. With only 10 event batteries, flexible neural parameters can fit
idiosyncrasies of this dataset, and validation estimates will vary substantially
depending on which batteries are held out.

The 508-parameter network is deliberately small, but that does not remove the
data limitation. Future evaluation must split by battery, compare against
simple survival baselines, report uncertainty, and avoid presenting the model
as production-ready.
