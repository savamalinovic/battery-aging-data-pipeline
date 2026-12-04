# Battery Aging Data Pipeline

How many discharge cycles remain before a lithium-ion battery shows a persistent drop in capacity? This project turns NASA battery experiments into auditable health data and predicts the timing of a degradation warning.

**NASA Li-ion `.mat` files → cycle validation → Parquet and health analytics → PyTorch survival model → batch inference and Streamlit**

[Run the demo](#quick-start) · [See the model evaluation](#model-evaluation) · [Check AWS deployment status](docs/aws_deploy.md)

![Held-out remaining-cycle error for the neural and baseline survival models](docs/images/ml_shared_risk_neural_survival/event_expected_rul_mae_comparison.png)

*Held-out timing error from the [shared-risk experiment](docs/ml_shared_risk_neural_survival.md#outer-test-comparison-all-batteries). The linear hazard baseline had the lowest mean absolute error.*

## Quick start

Run from the root of a fresh clone on Linux with Python 3.12. The [demo snapshot](demo/battery-aging-demo.zip) includes generated Parquet tables, held-out dashboard predictions, landmark features, and five PyTorch fold models with their fitted preprocessors. The demo uses CPU inference and needs no AWS account, dataset download, or training.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt -r requirements-ml-inference.txt
python -m zipfile -e demo/battery-aging-demo.zip .
python -m scripts.run_neural_survival_batch_local
python -m streamlit run dashboard/app.py
```

- **Batch inference** writes `data/ml/neural_survival_batch_predictions.parquet` and `data/ml/neural_survival_batch_eligibility.parquet`. The snapshot yields 17 latest-cycle predictions and eligibility records for 34 batteries. Ten batteries already reached the warning endpoint, and seven have metadata but no health-filtered rows.
- **Streamlit** opens at `http://localhost:8501`. Select **Neural Survival → OOF evaluation → B0005** and check **Show actual RUL** to compare predicted and observed remaining cycles. The tab also shows the held-out survival curve. **Ensemble diagnostic** shows the five-fold prediction and curve.

Use a fresh clone for snapshot extraction so it cannot replace your generated artifacts. See the [local run guide](docs/local_run.md) to rebuild from NASA data and regenerate the model bundle.

## What the pipeline does

- Extracts nested ZIPs, parses charge, discharge, and impedance cycles, and records structurally invalid cycles with validation errors.
- Writes cycle and measurement tables to Parquet. A separate health filter excludes implausible discharge measurements from state-of-health, degradation, and other dashboard summaries while retaining them in the cleaned discharge table.
- Builds model inputs from the current and earlier usable discharge cycles. Batch inference applies the same cycle eligibility and feature rules, records a reason for skipped batteries, and loads a SHA-256-verified bundle.

See the [data dictionary](docs/data_dictionary.md), [capacity and protocol audit](docs/capacity_protocol_audit.md), and [batch inference contract](docs/ml_neural_survival_batch_inference.md).

## Model evaluation

The shared-risk PyTorch model estimates the probability of reaching a **degradation warning** in future discharge cycles and derives remaining useful life (RUL) within a **200-cycle horizon**. The target is the first capacity reading at or below 80% of the mean of the first five usable discharges, confirmed when at least two of the next three usable readings also cross that threshold. The dashboard’s state-of-health end-of-life analytics use a separate 70% reference-capacity threshold. See the [target decision](docs/ml_survival_target_decision.md) and [landmark dataset](docs/ml_survival_dataset.md).

- **Battery-grouped validation.** Landmarks from one battery share a trajectory, so every battery stays in a single split within each fold. Preprocessing is fitted on training batteries. Validation batteries drive early stopping and candidate selection, and the outer test batteries supply out-of-fold (OOF) predictions.
- **Right-censoring.** Batteries without an observed warning contribute evidence of survival through their observed follow-up. Actual RUL is unknown for those batteries, so they are excluded from RUL error calculations.
- **Linear baseline.** A discrete-hazard model without hidden layers uses the same grouped test folds and provides a simpler reference for timing error and survival fit.

| Shared-risk experiment, means over five outer folds | Weighted survival NLL ↓ | Expected-RUL MAE on event landmarks ↓ |
| --- | ---: | ---: |
| Shared-risk neural model | 1.3014 | 49.85 cycles |
| Linear hazard baseline | 1.9499 | 17.38 cycles |

The neural model had lower negative log-likelihood (NLL), and the linear baseline had lower timing error. The cohort contains **27 batteries and 10 observed events**. Repeated predictions from the same battery add correlated observations, and individual batteries can substantially move the fold means. The results support an exploratory comparison on this cohort. See the [shared-risk experiment report](docs/ml_shared_risk_neural_survival.md) and [baseline report](docs/ml_survival_baseline_comparison.md).

**OOF evaluation** uses `neural_survival_oof_dashboard_predictions.parquet`. Each battery is scored by its own held-out fold. **Ensemble inference** averages the five fold survival curves for new inputs and historical diagnostics. Its historical predictions, including batch outputs, can include folds trained on those batteries. Accuracy figures come from OOF predictions, and ensemble spread measures disagreement among models. See the [inference bundle](docs/ml_neural_survival_inference.md) and [Streamlit prediction sources](docs/ml_neural_survival_dashboard.md).

## Current status

- **Local data pipeline** — MATLAB ingestion, cycle validation, health filtering, and Parquet analytics.
- **Local ML** — PyTorch survival model training, battery-grouped evaluation against a linear baseline, CPU batch inference with the five-fold ensemble, and a Streamlit view for held-out and ensemble predictions.
- **AWS data pipeline** — A one-off ECS/Fargate run processed input from S3 and published Parquet outputs to S3. The image push to ECR and the successful run are documented in the [AWS deployment notes](docs/aws_deploy.md).
- **Cloud ML** — The [S3 batch runner](docs/ml_neural_survival_s3.md) loads a versioned model bundle and writes prediction and eligibility artifacts before publishing a success marker. AWS execution of this ML runner and hosted Streamlit remain unverified.
