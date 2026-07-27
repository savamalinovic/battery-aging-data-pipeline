# Frozen neural-survival dashboard

The **Neural Survival** tab in the existing NASA Battery Health Dashboard shows
the frozen shared-risk discrete-time neural survival model. It predicts the
remaining cycles until a persistent capacity decline to at most 80% of the
battery's early causal capacity baseline, validated by the two-of-next-three
rule. This is a degradation-warning endpoint, not final NASA battery EOL.

## Prediction sources

**OOF evaluation** is the default and is the honest outcome-comparison view.
Every displayed battery/cycle was predicted by an outer fold that did not train
on that battery. The tab uses
`data/ml/neural_survival_oof_dashboard_predictions.parquet` for all displayed
actual-RUL and error comparisons.

**Ensemble diagnostic** uses
`data/ml/neural_survival_ensemble_predictions.parquet` only for separate,
clearly labelled diagnostics. It never presents actual RUL or accuracy because
the five-fold ensemble may include models that saw the historical battery.

Right-censored OOF rows deliberately retain null actual event cycle, actual RUL,
and error values. The dashboard displays those values as unavailable rather than
zero.

## Estimates and horizon

OOF main RUL values come directly from the battery’s stored held-out outer-fold
prediction. Its survival curve is reconstructed only from that same declared
held-out fold; that fold did not train on the selected battery.

Ensemble diagnostic values and survival curves use the frozen five-fold average.
They are for diagnostics only because component models may have trained on the
historical battery. Actual RUL and error are never shown in ensemble mode. A
conservative q25 warning line is shown only when frozen `warning_rul_q25` values
are available. It is not a confidence interval, and ensemble spread remains
model disagreement rather than calibrated uncertainty.

The dashboard reconstructs the selected curve without changing the model from
`models/neural_survival_inference_bundle`, using validated frozen feature inputs
in `data/ml/survival_landmark_dataset.parquet`. The model has 20 ten-cycle
intervals, so its maximum horizon is 200 cycles. That limit is a model horizon,
not proof that a battery will fail at cycle 200.

Low, Elevated, and High are display-only communication bands applied to the
stored 20-cycle event probability. They are not trained model outputs or
validated operational safety thresholds.

## Local launch

Generate the frozen bundle and prediction artifacts first when they are not
already available:

```bash
.venv/bin/python scripts/build_neural_survival_bundle_local.py
.venv/bin/python scripts/run_neural_survival_inference_local.py
```

Then launch the existing dashboard from the repository root:

```bash
.venv/bin/streamlit run dashboard/app.py
```

Open `http://localhost:8501`, then select the **Neural Survival** tab. Missing,
unreadable, invalid, mixed-source, or duplicate-key artifacts produce a clear
dashboard error; the tab does not substitute examples or fabricated predictions.
