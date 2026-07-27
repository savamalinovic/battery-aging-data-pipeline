"""Create exact-key-validated OOF and five-fold diagnostic artifacts."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from pipeline.ml.neural_survival_inference import build_oof_dashboard_predictions, load_neural_survival_bundle, required_inference_features, run_neural_survival_inference

def _validate_artifacts(oof:pd.DataFrame,ensemble:pd.DataFrame)->None:
    keys=["battery_id","prediction_cycle"]
    if len(oof)!=368 or oof.duplicated(keys).any() or set(oof.prediction_source)!={"outer_fold_oof"}: raise RuntimeError("OOF dashboard artifact failed row/key/source validation")
    censored=~oof.event_observed.astype(bool)
    if oof.loc[censored,["actual_event_cycle","actual_rul","absolute_expected_rul_error","signed_expected_rul_error"]].notna().any().any(): raise RuntimeError("censored OOF rows received fabricated actual values")
    if len(ensemble)!=368 or ensemble.duplicated(keys).any() or set(ensemble.prediction_source)!={"five_fold_ensemble_diagnostic"}: raise RuntimeError("ensemble artifact failed row/key/source validation")
    if not ensemble.evaluation_notice.astype(str).str.contains("not_honest_oof_or_test_accuracy",regex=False).all(): raise RuntimeError("ensemble diagnostic notice must explicitly reject OOF/test accuracy use")

def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--bundle-directory",type=Path,default=ROOT/"models/neural_survival_inference_bundle"); parser.add_argument("--landmark-dataset-path",type=Path,default=ROOT/"data/ml/survival_landmark_dataset.parquet"); parser.add_argument("--saved-oof-path",type=Path,default=ROOT/"data/ml/shared_risk_selected_oof_predictions.parquet"); parser.add_argument("--oof-output-path",type=Path,default=ROOT/"data/ml/neural_survival_oof_dashboard_predictions.parquet"); parser.add_argument("--ensemble-output-path",type=Path,default=ROOT/"data/ml/neural_survival_ensemble_predictions.parquet"); parser.add_argument("--include-calibrated-warning",action="store_true"); args=parser.parse_args()
    landmarks=pd.read_parquet(args.landmark_dataset_path); oof=build_oof_dashboard_predictions(pd.read_parquet(args.saved_oof_path),landmarks)
    bundle=load_neural_survival_bundle(args.bundle_directory); inputs=landmarks.loc[:,["battery_id","prediction_cycle",*required_inference_features(bundle)]]
    ensemble=run_neural_survival_inference(bundle,inputs,include_calibrated_warning=args.include_calibrated_warning).predictions; ensemble.insert(0,"prediction_source","five_fold_ensemble_diagnostic"); ensemble["evaluation_notice"]="diagnostic_only_not_honest_oof_or_test_accuracy"
    _validate_artifacts(oof,ensemble); args.oof_output_path.parent.mkdir(parents=True,exist_ok=True); args.ensemble_output_path.parent.mkdir(parents=True,exist_ok=True); oof.to_parquet(args.oof_output_path,index=False); ensemble.to_parquet(args.ensemble_output_path,index=False)
    print(f"oof_dashboard_rows={len(oof)} path={args.oof_output_path}"); print(f"ensemble_rows={len(ensemble)} path={args.ensemble_output_path}")
if __name__=="__main__": main()
