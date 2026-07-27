"""Run the validation-fitted intercept policy for frozen shared-risk models."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/nasa-battery-matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pipeline.ml.calibrate_neural_survival import battery_level_table, run_neural_survival_calibration

def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def _metrics(comparison):
    return comparison.loc[(comparison.evaluation_scope == "landmark") & (comparison.subset == "all")].pivot(index="metric", columns="variant", values="value")

def _plots(oof, folds, comparison, output):
    output.mkdir(parents=True, exist_ok=True)
    event = oof.loc[oof.event_observed.astype(bool)].copy()
    actual = event.remaining_observed_duration.to_numpy(float)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.scatter(actual, event.original_expected_rul, label="Original")
    ax.scatter(actual, event.calibrated_expected_rul, marker="x", label="Calibrated")
    ax.plot([0, 200], [0, 200], "k--", linewidth=.9)
    ax.set(xlabel="Observed remaining duration", ylabel="Expected RUL", title="Expected RUL before and after policy application")
    ax.legend(); _save(fig, output / "expected_rul_predicted_vs_actual.png")
    metrics = _metrics(comparison)
    limits = (10, 20, 30, 50); x = np.arange(len(limits))
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ax.bar(x-.18, [metrics.loc[f"expected_rul_within_{n}", "original"] * 100 for n in limits], .36, label="Original")
    ax.bar(x+.18, [metrics.loc[f"expected_rul_within_{n}", "calibrated"] * 100 for n in limits], .36, label="Calibrated")
    ax.set_xticks(x, [f"+/-{n}" for n in limits]); ax.set(ylim=(0,100), ylabel="Event landmarks (%)", title="Within-threshold expected-RUL accuracy"); ax.legend()
    _save(fig, output / "within_threshold_before_after.png")
    brier = comparison.loc[(comparison.evaluation_scope == "landmark") & comparison.subset.str.startswith("horizon_") & comparison.variant.isin(["original", "calibrated"]) & comparison.metric.eq("brier_score")].copy()
    brier["horizon"] = brier["subset"].str.replace("horizon_", "", regex=False).astype(int)
    fig, ax = plt.subplots(figsize=(6.6,4.3))
    for variant in ("original", "calibrated"):
        rows = brier.loc[brier.variant.eq(variant)].sort_values("horizon")
        ax.plot(rows.horizon, rows.value, marker="o", label=variant.title())
    ax.set(xlabel="Horizon (cycles)", ylabel="Brier score", title="Outer-test Brier score by horizon"); ax.legend()
    _save(fig, output / "brier_score_by_horizon.png")
    battery = battery_level_table(oof); colors=np.where(battery.calibration_error_change < 0, "#2a9d8f", "#e76f51")
    fig, ax = plt.subplots(figsize=(8.8,4.5)); ax.bar(np.arange(len(battery)), battery.calibration_error_change, color=colors); ax.axhline(0,color="black",linewidth=.8)
    ax.set_xticks(np.arange(len(battery)), battery.battery_id, rotation=30); ax.set(ylabel="Calibrated - original MAE", title="Battery-level error change (green improves)")
    _save(fig, output / "battery_level_error_change.png")
    fig, ax = plt.subplots(figsize=(6.2,4.3)); ax.bar(folds.fold_number-.18,folds.identity_outer_test_nll,.36,label="Original"); ax.bar(folds.fold_number+.18,folds.calibrated_outer_test_nll,.36,label="Calibrated")
    ax.set(xlabel="Fold",ylabel="Weighted NLL",title="Outer-test NLL by fold"); ax.legend(); _save(fig, output / "fold_nll_before_after.png")
    for battery_id in ("B0045","B0051","B0006","B0018","B0007","B0047"):
        rows=oof.loc[oof.battery_id.eq(battery_id)].sort_values("prediction_cycle")
        if rows.empty: continue
        fig, ax=plt.subplots(figsize=(7.2,4.5))
        ax.plot(rows.prediction_cycle,rows.calibrated_predicted_rul_q25,marker="o",label="q25 warning")
        ax.plot(rows.prediction_cycle,rows.calibrated_expected_rul,marker="o",label="Expected")
        ax.plot(rows.prediction_cycle,rows.calibrated_predicted_median_rul,marker="o",label="Median")
        if rows.event_observed.iloc[0]: ax.plot(rows.prediction_cycle,rows.remaining_observed_duration,"k--",label="Actual")
        ax.set(xlabel="Prediction cycle",ylabel="Cycles",title=f"{battery_id}: q25 / expected / median / actual"); ax.legend(fontsize=8)
        _save(fig, output / f"{battery_id.lower()}_comparison.png")

def _table(frame, columns, digits=3):
    lines=["| "+" | ".join(columns)+" |","|"+"|".join(["---"]*len(columns))+"|"]
    for _, row in frame.iterrows():
        values=[f"{row[c]:.{digits}f}" if isinstance(row[c],(float,np.floating)) else str(row[c]) for c in columns]
        lines.append("| "+" | ".join(values)+" |")
    return "\n".join(lines)

def largest_improvements(battery: pd.DataFrame, count: int = 3) -> tuple[pd.DataFrame, float]:
    """Return the largest MAE reductions and their gross-improvement share."""
    improved = battery.loc[battery["calibration_error_change"] < 0].copy()
    largest = improved.nsmallest(count, "calibration_error_change").copy()
    largest["mae_reduction"] = -largest["calibration_error_change"]
    gross_reduction = float((-improved["calibration_error_change"]).sum())
    share = float(largest["mae_reduction"].sum() / gross_reduction) if gross_reduction else np.nan
    return largest, share

def _report(path, folds, comparison, oof):
    m=_metrics(comparison)
    f=lambda n,v: f"{m.loc[n,v]:.4f}"
    fold_columns=["fold_number","fitted_beta","applied_beta","applied_calibration_policy","fallback_reason","identity_validation_nll","calibrated_validation_nll","identity_outer_test_nll","calibrated_outer_test_nll","optimizer_status"]
    brier=[]
    for h in (10,20,50,100,200):
        z=comparison.loc[(comparison.evaluation_scope=="landmark") & comparison.subset.eq(f"horizon_{h}") & comparison.metric.eq("brier_score")].set_index("variant").value
        brier.append({"Horizon":h,"Original":z["original"],"Calibrated":z["calibrated"]})
    thresholds=pd.DataFrame([{"Threshold":f"+/-{n}","Original expected":m.loc[f"expected_rul_within_{n}","original"]*100,"Calibrated expected":m.loc[f"expected_rul_within_{n}","calibrated"]*100,"Calibrated q25":m.loc[f"q25_rul_within_{n}","calibrated_q25"]*100} for n in (10,20,30,50)])
    battery=battery_level_table(oof)
    bcols=["battery_id","actual_event_cycle","original_expected_event_cycle_error","calibrated_expected_event_cycle_error","calibrated_q25_event_cycle_error","original_expected_rul_mae","calibrated_expected_rul_mae","calibrated_q25_rul_mae","original_expected_rul_bias","calibrated_expected_rul_bias","calibrated_q25_rul_bias","number_of_landmarks","calibration_outcome"]
    improved=", ".join(battery.loc[battery.calibration_outcome.eq("improved"),"battery_id"]) or "none"
    worsened=", ".join(battery.loc[battery.calibration_outcome.eq("worsened"),"battery_id"]) or "none"
    largest, largest_share = largest_improvements(battery)
    largest_text = ", ".join(
        f"{row.battery_id} ({row.mae_reduction:.2f} cycles)"
        for _, row in largest.iterrows()
    )
    q25="useful as an optional conservative warning" if m.loc["q25_rul_mae","calibrated_q25"] <= m.loc["expected_rul_mae","calibrated"] else "too early to use as a general RUL estimate"
    path.write_text(f"""# Validation-fitted neural-survival intercept policy

This post-hoc experiment adds one common intercept beta to frozen shared-risk logits. It does not retrain or modify the neural network, architecture, features, endpoint, landmarks, censoring, weights, or grouped folds.

## Policy and coefficients

Beta is fitted only on each outer fold's validation batteries. A successful fit is applied to the untouched outer-test batteries under the predeclared validation_fitted_intercept policy. This is not independent validation selection: beta optimized validation NLL on those same rows. Identity validation NLL is only a diagnostic reference; identity_fallback is used only if fitting fails or validation information is insufficient. Outer-test results evaluate the policy and never determine application.

{_table(folds[fold_columns],fold_columns,5)}

## Landmark-weighted outer-test metrics

| Metric | Original | Calibrated | Calibrated q25 |
|---|---:|---:|---:|
| Weighted NLL | {f("weighted_outer_test_nll","original")} | {f("weighted_outer_test_nll","calibrated")} | — |
| Expected RUL MAE | {f("expected_rul_mae","original")} | {f("expected_rul_mae","calibrated")} | — |
| Expected RUL bias | {f("expected_rul_bias","original")} | {f("expected_rul_bias","calibrated")} | — |
| Expected RUL median absolute error | {f("expected_rul_median_absolute_error","original")} | {f("expected_rul_median_absolute_error","calibrated")} | — |
| Median RUL MAE | {f("median_rul_mae","original")} | {f("median_rul_mae","calibrated")} | — |
| Median RUL bias | {f("median_rul_bias","original")} | {f("median_rul_bias","calibrated")} | — |
| Median 200-cycle saturation | {f("median_rul_200_saturation","original")} | {f("median_rul_200_saturation","calibrated")} | — |
| q25 RUL MAE | — | — | {f("q25_rul_mae","calibrated_q25")} |
| q25 RUL bias | — | — | {f("q25_rul_bias","calibrated_q25")} |
| q25 median absolute error | — | — | {f("q25_rul_median_absolute_error","calibrated_q25")} |

Expected MAE changes from {f("expected_rul_mae","original")} to {f("expected_rul_mae","calibrated")}; median MAE from {f("median_rul_mae","original")} to {f("median_rul_mae","calibrated")}; positive expected bias remains {f("expected_rul_bias","calibrated")}. NLL changes from {f("weighted_outer_test_nll","original")} to {f("weighted_outer_test_nll","calibrated")}.

## Thresholds and Brier scores

{_table(thresholds,list(thresholds.columns),2)}

{_table(pd.DataFrame(brier),["Horizon","Original","Calibrated"],4)}

The comparison artifact also reports equal-battery-weighted, fold-level, event-battery-level, and remaining-duration-band metrics (<=20, 21-50, 51-100, >100). Censored follow-up is never treated as actual RUL.

## Battery-level event results

{_table(battery[bcols],bcols,2)}

Improved batteries: {improved}. Worsened batteries: {worsened}. The three largest MAE reductions are {largest_text}; together they account for {largest_share:.1%} of gross MAE reduction across improved batteries only.

## q25 and recommendation

q25 is the first modeled time cumulative event probability reaches 25%, equivalently survival <=75%. It is an event-time quantile, not a confidence interval, and is intentionally earlier than median RUL; an earlier warning is not automatically a more accurate RUL estimate. By its event-only metrics, q25 is {q25}.

Original shared-risk remains the primary probabilistic survival model: calibration improves timing MAE/bias but worsens NLL and must be read with the Brier table. Calibrated expected RUL is an optional warning-timing trade-off, not a uniformly better bundle. Do not use outer-test results for another tuning round.

![Threshold accuracy](images/ml_neural_survival_calibration/within_threshold_before_after.png)
![Brier score](images/ml_neural_survival_calibration/brier_score_by_horizon.png)
![Battery error change](images/ml_neural_survival_calibration/battery_level_error_change.png)
![Fold NLL](images/ml_neural_survival_calibration/fold_nll_before_after.png)
""",encoding="utf-8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path",type=Path,default=PROJECT_ROOT/"data/ml/survival_landmark_dataset.parquet")
    parser.add_argument("--frozen-model-directory",type=Path,default=PROJECT_ROOT/"models/neural_survival_shared_risk_selected")
    parser.add_argument("--saved-oof-path",type=Path,default=PROJECT_ROOT/"data/ml/shared_risk_selected_oof_predictions.parquet")
    parser.add_argument("--fold-results-path",type=Path,default=PROJECT_ROOT/"data/ml/neural_survival_calibration_fold_results.parquet")
    parser.add_argument("--calibrated-oof-path",type=Path,default=PROJECT_ROOT/"data/ml/neural_survival_calibrated_oof_predictions.parquet")
    parser.add_argument("--comparison-path",type=Path,default=PROJECT_ROOT/"data/ml/neural_survival_calibration_comparison.parquet")
    parser.add_argument("--plot-directory",type=Path,default=PROJECT_ROOT/"docs/images/ml_neural_survival_calibration")
    parser.add_argument("--report-path",type=Path,default=PROJECT_ROOT/"docs/ml_neural_survival_calibration.md")
    args=parser.parse_args()
    result=run_neural_survival_calibration(pd.read_parquet(args.dataset_path),frozen_model_directory=args.frozen_model_directory,saved_oof_predictions_path=args.saved_oof_path,fold_results_path=args.fold_results_path,calibrated_oof_path=args.calibrated_oof_path,comparison_path=args.comparison_path)
    _plots(result.oof_predictions,result.fold_results,result.comparison,args.plot_directory)
    _report(args.report_path,result.fold_results,result.comparison,result.oof_predictions)
    print(result.fold_results[["fold_number","fitted_beta","applied_beta","applied_calibration_policy"]].to_string(index=False))
if __name__ == "__main__":
    main()
