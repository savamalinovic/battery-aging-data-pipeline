from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import pipeline.ml.build_neural_survival_bundle as builder
from pipeline.ml.neural_survival_inference import BundleIntegrityError, BundleValidationError, InferenceInputError, build_oof_dashboard_predictions, load_neural_survival_bundle, required_inference_features, run_neural_survival_inference

ROOT=Path(__file__).resolve().parents[1]; SOURCE=ROOT/"models/neural_survival_shared_risk_selected"; CALIBRATION=ROOT/"data/ml/neural_survival_calibration_fold_results.parquet"
@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    path=tmp_path_factory.mktemp("bundle")/"runtime"; builder.build_neural_survival_bundle(SOURCE,CALIBRATION,path); return load_neural_survival_bundle(path)
def inputs(bundle,n=2):
    data=pd.read_parquet(ROOT/"data/ml/survival_landmark_dataset.parquet"); return data.loc[:n-1,["battery_id","prediction_cycle",*required_inference_features(bundle)]].copy()
def copied(tmp_path,bundle):
    path=tmp_path/"bundle"; shutil.copytree(bundle.path,path); return path
def manifest(path): return json.loads((path/"manifest.json").read_text())
def write_json(path,value): path.write_text(json.dumps(value))
def write_manifest(path,value): write_json(path/"manifest.json",value)
def refresh_metadata_hash(path,value,filename):
    fold=value["folds"][0]; fold["source_metadata_sha256"][filename]=builder.sha256_file(path/"fold_1"/filename)
def recursive_hashes(path):
    return {item.relative_to(path).as_posix():builder.sha256_file(item) for item in sorted(path.rglob("*")) if item.is_file()}

@pytest.mark.parametrize("artifact",["selected_model_checkpoint.pt","fitted_preprocessor.joblib","model_config_metadata.json","preprocessing_metadata.json"])
def test_hash_corruption_is_rejected(tmp_path,bundle,artifact):
    path=copied(tmp_path,bundle)
    with (path/"fold_1"/artifact).open("ab") as handle: handle.write(b"corrupt")
    with pytest.raises(BundleIntegrityError): load_neural_survival_bundle(path)
def test_missing_manifest_field_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); del value["model_family"]; write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
@pytest.mark.parametrize("field,value",[("name","wrong"),("hidden_layers",[8]),("risk_head_has_bias",True)])
def test_architecture_metadata_mismatch_is_rejected(tmp_path,bundle,field,value):
    path=copied(tmp_path,bundle); value_manifest=manifest(path); value_manifest["folds"][0]["architecture"][field]=value; write_manifest(path,value_manifest)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_reversed_input_feature_order_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); value["folds"][0]["feature_policy"]["input_feature_order"].reverse(); write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_missing_input_feature_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); value["folds"][0]["feature_policy"]["input_feature_order"].pop(); write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_duplicate_input_feature_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); policy=value["folds"][0]["feature_policy"]; policy["input_feature_order"].append(policy["input_feature_order"][0])
    metadata_path=path/"fold_1"/"preprocessing_metadata.json"; preprocessing=json.loads(metadata_path.read_text()); preprocessing["input_feature_order"]=list(policy["input_feature_order"]); write_json(metadata_path,preprocessing); refresh_metadata_hash(path,value,"preprocessing_metadata.json"); write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_reversed_transformed_feature_order_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); policy=value["folds"][0]["feature_policy"]; policy["transformed_feature_order"].reverse()
    metadata_path=path/"fold_1"/"preprocessing_metadata.json"; preprocessing=json.loads(metadata_path.read_text()); preprocessing["transformed_feature_order"]=list(policy["transformed_feature_order"]); write_json(metadata_path,preprocessing); refresh_metadata_hash(path,value,"preprocessing_metadata.json"); write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_duplicate_transformed_feature_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); policy=value["folds"][0]["feature_policy"]; policy["transformed_feature_order"][-1]=policy["transformed_feature_order"][0]
    metadata_path=path/"fold_1"/"preprocessing_metadata.json"; preprocessing=json.loads(metadata_path.read_text()); preprocessing["transformed_feature_order"]=list(policy["transformed_feature_order"]); write_json(metadata_path,preprocessing); refresh_metadata_hash(path,value,"preprocessing_metadata.json"); write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_battery_id_neural_feature_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); policy=value["folds"][0]["feature_policy"]; policy["feature_names"][0]="battery_id"; policy["transformed_feature_order"][0]="battery_id"
    model_path=path/"fold_1"/"model_config_metadata.json"; model_metadata=json.loads(model_path.read_text()); model_metadata["feature_names"]=list(policy["feature_names"]); write_json(model_path,model_metadata); refresh_metadata_hash(path,value,"model_config_metadata.json")
    preprocessing_path=path/"fold_1"/"preprocessing_metadata.json"; preprocessing=json.loads(preprocessing_path.read_text()); preprocessing["transformed_feature_order"]=list(policy["transformed_feature_order"]); write_json(preprocessing_path,preprocessing); refresh_metadata_hash(path,value,"preprocessing_metadata.json"); write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_dropout_mismatch_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); value["folds"][0]["architecture"]["dropout"]+=0.1; write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_trainable_parameter_count_mismatch_is_rejected(tmp_path,bundle):
    path=copied(tmp_path,bundle); value=manifest(path); value["folds"][0]["architecture"]["trainable_parameter_count"]+=1; write_manifest(path,value)
    with pytest.raises(BundleValidationError): load_neural_survival_bundle(path)
def test_models_are_eval_and_inference_is_deterministic(bundle):
    one=run_neural_survival_inference(bundle,inputs(bundle,1)); first=run_neural_survival_inference(bundle,inputs(bundle)); second=run_neural_survival_inference(bundle,inputs(bundle))
    assert len(one.predictions)==1 and len(first.predictions)==2 and all(not fold.model.training for fold in bundle.folds)
    assert np.array_equal(first.ensemble_survival,second.ensemble_survival); pd.testing.assert_frame_equal(first.predictions,second.predictions)
    assert np.all(np.diff(first.ensemble_survival,axis=1)<=1e-7)
    assert np.allclose(first.predictions.predicted_event_cycle,first.predictions.prediction_cycle+first.predictions.predicted_expected_rul)
    assert set(first.predictions.model_spread_label)=={"model_disagreement_not_confidence_interval"}
def test_input_contract_rejections(bundle):
    data=inputs(bundle,1)
    with pytest.raises(InferenceInputError): run_neural_survival_inference(bundle,data.drop(columns=[required_inference_features(bundle)[0]]))
    bad=data.copy(); bad["capacity_ah"]=np.inf
    with pytest.raises(InferenceInputError): run_neural_survival_inference(bundle,bad)
    duplicate=pd.concat([data,data.iloc[:,[2]]],axis=1)
    with pytest.raises(InferenceInputError): run_neural_survival_inference(bundle,duplicate)
    bad=data.assign(event_observed=False)
    with pytest.raises(InferenceInputError): run_neural_survival_inference(bundle,bad)
def test_warning_does_not_change_primary_and_beta_is_used(bundle):
    data=inputs(bundle,2); base=run_neural_survival_inference(bundle,data); warning=run_neural_survival_inference(bundle,data,include_calibrated_warning=True)
    assert "warning_rul_q25" not in base.predictions and "warning_rul_q25" in warning.predictions
    assert np.array_equal(base.ensemble_survival,warning.ensemble_survival)
    assert (warning.predictions.warning_rul_q25<=warning.predictions.warning_median_rul).all()
    changed=list(bundle.folds); changed[0]=changed[0].__class__(changed[0].fold_number,changed[0].model_feature_names,changed[0].raw_input_feature_names,changed[0].calibration_beta+2.0,changed[0].model,changed[0].preprocessor); altered=bundle.__class__(bundle.path,bundle.manifest,tuple(changed))
    assert not np.array_equal(warning.warning_survival,run_neural_survival_inference(altered,data,include_calibrated_warning=True).warning_survival)
def test_expected_is_from_mean_survival_not_mean_fold_rul(bundle):
    result=run_neural_survival_inference(bundle,inputs(bundle,2)); from pipeline.ml.discrete_time_survival import restricted_expected_rul_from_survival
    derived=restricted_expected_rul_from_survival(__import__("torch").as_tensor(result.ensemble_survival)).numpy()
    fold_mean=restricted_expected_rul_from_survival(__import__("torch").as_tensor(result.fold_survival).reshape(-1,20)).reshape(2,5).numpy().mean(1)
    assert np.allclose(result.predictions.predicted_expected_rul,derived)
def oof_sources(): return pd.read_parquet(ROOT/"data/ml/shared_risk_selected_oof_predictions.parquet"),pd.read_parquet(ROOT/"data/ml/survival_landmark_dataset.parquet")
def test_oof_exact_keys_and_values():
    saved,landmarks=oof_sources(); out=build_oof_dashboard_predictions(saved,landmarks); merged=out.merge(saved,on=["battery_id","prediction_cycle","fold_number"],validate="one_to_one")
    assert len(out)==368 and not out.duplicated(["battery_id","prediction_cycle"]).any() and set(out.prediction_source)=={"outer_fold_oof"}
    assert (merged.predicted_expected_rul-merged.predicted_restricted_expected_rul).abs().max()==0.0
def test_oof_missing_extra_duplicate_and_fold_errors_are_rejected():
    saved,landmarks=oof_sources()
    with pytest.raises(ValueError): build_oof_dashboard_predictions(saved.iloc[:-1],landmarks)
    extra=saved.copy(); extra.loc[len(extra)]=extra.iloc[0].to_dict(); extra.loc[len(extra)-1,"prediction_cycle"]=999
    with pytest.raises(ValueError): build_oof_dashboard_predictions(extra,landmarks)
    with pytest.raises(ValueError): build_oof_dashboard_predictions(pd.concat([saved,saved.iloc[[0]]]),landmarks)
    wrong=saved.copy(); battery=wrong.battery_id.iloc[0]; wrong.loc[wrong.battery_id.eq(battery).idxmax(),"fold_number"]=99
    with pytest.raises(ValueError): build_oof_dashboard_predictions(wrong,landmarks)
def test_oof_actuals_and_censoring_are_correct():
    saved,landmarks=oof_sources(); out=build_oof_dashboard_predictions(saved,landmarks); censored=~out.event_observed.astype(bool); event=~censored
    assert out.loc[censored,["actual_event_cycle","actual_rul","absolute_expected_rul_error","signed_expected_rul_error"]].isna().all().all()
    context=landmarks.loc[:,["battery_id","prediction_cycle","event_cycle","remaining_observed_duration"]]; merged=out.merge(context,on=["battery_id","prediction_cycle"])
    assert np.allclose(merged.loc[event,"actual_rul"],merged.loc[event,"remaining_observed_duration"]) and (merged.loc[event,"actual_event_cycle"].astype(int)==merged.loc[event,"event_cycle"].astype(int)).all()
def test_atomic_build_failure_preserves_previous_bundle(tmp_path,monkeypatch):
    destination=tmp_path/"runtime"; builder.build_neural_survival_bundle(SOURCE,CALIBRATION,destination); before=recursive_hashes(destination); original_replace=builder.os.replace; replacements=[]; moved_to_backup=False
    def fail_temporary_promotion(source,target):
        nonlocal moved_to_backup
        source=Path(source); target=Path(target); replacements.append((source,target))
        if source==destination and target.name.startswith(f".{destination.name}.previous-"):
            moved_to_backup=True; return original_replace(source,target)
        if moved_to_backup and source.name.startswith(f".{destination.name}.tmp-") and target==destination:
            raise OSError("intentional temporary promotion failure")
        return original_replace(source,target)
    monkeypatch.setattr(builder.os,"replace",fail_temporary_promotion)
    with pytest.raises(OSError,match="intentional temporary promotion failure"): builder.build_neural_survival_bundle(SOURCE,CALIBRATION,destination)
    assert moved_to_backup and destination.is_dir() and recursive_hashes(destination)==before
    assert len(replacements)==3 and replacements[2][0].name.startswith(f".{destination.name}.previous-") and replacements[2][1]==destination
    assert not list(tmp_path.glob(f".{destination.name}.tmp-*")) and not list(tmp_path.glob(f".{destination.name}.previous-*"))
def test_deterministic_rebuild_has_identical_hashes(tmp_path):
    one=tmp_path/"one"; two=tmp_path/"two"; builder.build_neural_survival_bundle(SOURCE,CALIBRATION,one); builder.build_neural_survival_bundle(SOURCE,CALIBRATION,two)
    assert (one/"manifest.json").read_bytes()==(two/"manifest.json").read_bytes() and builder.sha256_file(one/"fold_1/selected_model_checkpoint.pt")==builder.sha256_file(two/"fold_1/selected_model_checkpoint.pt")
