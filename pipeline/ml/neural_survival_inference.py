"""Validated CPU inference and honest-OOF export for frozen survival folds."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from pipeline.ml.build_neural_survival_bundle import (BUNDLE_FORMAT_VERSION, ENDPOINT_DEFINITION, INTERVAL_WIDTH, MAXIMUM_HORIZON, MODEL_FAMILY, NUMBER_OF_INTERVALS, PRIMARY_INFERENCE_POLICY, VALIDATION_RULE, WARNING_POLICY, sha256_file)
from pipeline.ml.discrete_time_survival import event_probability_by_horizon, logits_to_survival, median_rul_from_survival, q25_rul_from_survival, restricted_expected_rul_from_survival
from pipeline.ml.shared_risk_neural_survival import SharedRiskNeuralSurvivalMLP

HORIZONS = (10, 20, 50, 100, 200)
OOF_KEYS = ("battery_id", "prediction_cycle")
FORBIDDEN_INFERENCE_COLUMNS = {"event_observed", "remaining_observed_duration", "event_cycle", "censor_cycle"}
OOF_DASHBOARD_COLUMNS = ("battery_id", "prediction_cycle", "fold_number", "event_observed", "actual_event_cycle", "actual_rul", "predicted_expected_rul", "predicted_median_rul", "predicted_event_cycle_expected", "predicted_event_cycle_median", "event_probability_10", "event_probability_20", "event_probability_50", "event_probability_100", "event_probability_200", "absolute_expected_rul_error", "signed_expected_rul_error", "endpoint_definition", "validation_rule", "prediction_source")
OOF_REQUIRED_COLUMNS = {"battery_id", "prediction_cycle", "fold_number", "event_observed", "remaining_observed_duration", "predicted_restricted_expected_rul", "predicted_median_rul", *(f"event_probability_{horizon}" for horizon in HORIZONS)}
LANDMARK_OOF_COLUMNS = {"battery_id", "prediction_cycle", "event_observed", "event_cycle", "endpoint_definition", "validation_rule"}

class BundleValidationError(ValueError): pass
class BundleIntegrityError(ValueError): pass
class InferenceInputError(ValueError): pass

@dataclass(frozen=True)
class FoldRuntime:
    fold_number: int; model_feature_names: tuple[str, ...]; raw_input_feature_names: tuple[str, ...]; calibration_beta: float; model: SharedRiskNeuralSurvivalMLP; preprocessor: object
@dataclass(frozen=True)
class NeuralSurvivalBundle:
    path: Path; manifest: dict[str, Any]; folds: tuple[FoldRuntime, ...]
@dataclass(frozen=True)
class NeuralSurvivalInferenceResult:
    predictions: pd.DataFrame; ensemble_survival: np.ndarray; fold_survival: np.ndarray; warning_survival: np.ndarray | None

def _need(source: dict[str, Any], field: str) -> Any:
    if field not in source: raise BundleValidationError(f"manifest is missing required field: {field}")
    return source[field]

def _verify_hash(path: Path, expected: object, label: str) -> None:
    if not isinstance(expected, str) or len(expected) != 64: raise BundleValidationError(f"invalid SHA-256 for {label}")
    if not path.is_file(): raise BundleIntegrityError(f"missing bundle artifact: {path}")
    if sha256_file(path) != expected: raise BundleIntegrityError(f"SHA-256 mismatch for {label}: {path}")

def _validate_manifest(value: object) -> dict[str, Any]:
    if not isinstance(value, dict): raise BundleValidationError("manifest must be a JSON object")
    expected={"bundle_format_version":BUNDLE_FORMAT_VERSION,"model_family":MODEL_FAMILY,"endpoint_definition":ENDPOINT_DEFINITION,"validation_rule":VALIDATION_RULE,"interval_width":INTERVAL_WIDTH,"number_of_intervals":NUMBER_OF_INTERVALS,"maximum_horizon":MAXIMUM_HORIZON,"primary_inference_policy":PRIMARY_INFERENCE_POLICY,"optional_warning_policy":WARNING_POLICY}
    for field, wanted in expected.items():
        if _need(value,field)!=wanted: raise BundleValidationError(f"manifest has unexpected {field}")
    folds=_need(value,"folds")
    if _need(value,"fold_model_count")!=5 or not isinstance(folds,list) or len(folds)!=5 or [x.get("fold_number") for x in folds if isinstance(x,dict)]!=[1,2,3,4,5]: raise BundleValidationError("manifest must declare ordered folds 1 through 5")
    if "not confidence intervals" not in str(_need(value,"ensemble_spread_statement")).lower(): raise BundleValidationError("manifest must label model spread as not confidence intervals")
    required={"fold_number","architecture","feature_policy","checkpoint_filename","preprocessor_filename","model_metadata_filename","preprocessing_metadata_filename","checkpoint_sha256","preprocessor_sha256","source_metadata_sha256","calibration_beta","random_seed"}
    for fold in folds:
        missing=sorted(required.difference(fold));
        if missing: raise BundleValidationError("manifest fold is missing: "+", ".join(missing))
        if not isinstance(fold["architecture"],dict) or not isinstance(fold["feature_policy"],dict): raise BundleValidationError("manifest architecture and feature policy must be objects")
    return value

def validate_neural_survival_bundle_manifest(value: object) -> dict[str, Any]:
    """Validate a frozen bundle manifest without loading any model artifacts."""
    return _validate_manifest(value)

def _same(name: str, actual: object, expected: object, number: int) -> None:
    if actual != expected: raise BundleValidationError(f"fold {number} {name} differs between manifest and model metadata")

def _feature_list(value: object, name: str, number: int) -> list[str]:
    if not isinstance(value,list) or not value: raise BundleValidationError(f"fold {number} {name} must be a nonempty list")
    if any(not isinstance(item,str) or not item for item in value): raise BundleValidationError(f"fold {number} {name} must contain nonempty strings")
    if len(value)!=len(set(value)): raise BundleValidationError(f"fold {number} {name} must not contain duplicates")
    return value

def _load_fold(bundle_path: Path, entry: dict[str, Any]) -> FoldRuntime:
    number=int(entry["fold_number"]); directory=bundle_path/f"fold_{number}"
    checkpoint_path=directory/entry["checkpoint_filename"]; preprocessor_path=directory/entry["preprocessor_filename"]; metadata_path=directory/entry["model_metadata_filename"]; preprocessing_path=directory/entry["preprocessing_metadata_filename"]
    # Hash checks intentionally precede *all* deserialization.
    _verify_hash(checkpoint_path,entry["checkpoint_sha256"],f"fold {number} checkpoint"); _verify_hash(preprocessor_path,entry["preprocessor_sha256"],f"fold {number} preprocessor")
    hashes=entry["source_metadata_sha256"]
    if not isinstance(hashes,dict): raise BundleValidationError(f"fold {number} source_metadata_sha256 must be an object")
    _verify_hash(metadata_path,hashes.get("model_config_metadata.json"),f"fold {number} model metadata"); _verify_hash(preprocessing_path,hashes.get("preprocessing_metadata.json"),f"fold {number} preprocessing metadata")
    metadata=json.loads(metadata_path.read_text(encoding="utf-8")); preprocessing=json.loads(preprocessing_path.read_text(encoding="utf-8")); architecture=entry["architecture"]; policy=entry["feature_policy"]
    if not isinstance(metadata,dict) or not isinstance(preprocessing,dict): raise BundleValidationError(f"fold {number} metadata files must contain JSON objects")
    input_features=_feature_list(policy.get("input_feature_order"),"manifest input_feature_order",number)
    preprocessing_inputs=_feature_list(preprocessing.get("input_feature_order"),"preprocessing input_feature_order",number)
    feature_names=_feature_list(policy.get("feature_names"),"manifest feature_names",number)
    metadata_features=_feature_list(metadata.get("feature_names"),"model metadata feature_names",number)
    transformed_features=_feature_list(policy.get("transformed_feature_order"),"manifest transformed_feature_order",number)
    preprocessing_transformed=_feature_list(preprocessing.get("transformed_feature_order"),"preprocessing transformed_feature_order",number)
    for field in ("name","hidden_layers","dropout","risk_head_has_bias"):
        metadata_field={"name":"architecture"}.get(field,field); _same(field,architecture.get(field),metadata.get(metadata_field),number)
    if "trainable_parameter_count" in metadata: _same("trainable_parameter_count",architecture.get("trainable_parameter_count"),metadata["trainable_parameter_count"],number)
    _same("input feature order",input_features,preprocessing_inputs,number)
    _same("feature names",feature_names,metadata_features,number)
    _same("transformed feature order",transformed_features,preprocessing_transformed,number)
    if "battery_id" in feature_names: raise BundleValidationError(f"fold {number} battery_id must not be a neural feature")
    if feature_names != transformed_features: raise BundleValidationError(f"fold {number} model and transformed feature order differ")
    training=metadata.get("training_config",{}); _same("number_of_intervals",NUMBER_OF_INTERVALS,training.get("number_of_intervals"),number)
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    if not isinstance(checkpoint,dict) or "model_state_dict" not in checkpoint: raise BundleValidationError(f"fold {number} checkpoint does not contain model_state_dict")
    _same("number_of_intervals",NUMBER_OF_INTERVALS,checkpoint.get("number_of_intervals"),number)
    model=SharedRiskNeuralSurvivalMLP(number_of_features=len(feature_names),number_of_intervals=NUMBER_OF_INTERVALS,hidden_layers=tuple(architecture["hidden_layers"]),dropout=float(architecture["dropout"]))
    model.load_state_dict(checkpoint["model_state_dict"],strict=True); model.to("cpu"); model.eval()
    return FoldRuntime(number,tuple(feature_names),tuple(input_features),float(entry["calibration_beta"]),model,joblib.load(preprocessor_path))

def load_neural_survival_bundle(bundle_directory: Path) -> NeuralSurvivalBundle:
    path=Path(bundle_directory); manifest_path=path/"manifest.json"
    if not manifest_path.is_file(): raise BundleValidationError(f"bundle manifest is missing: {manifest_path}")
    try: manifest=validate_neural_survival_bundle_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as exc: raise BundleValidationError("bundle manifest is not valid JSON") from exc
    return NeuralSurvivalBundle(path,manifest,tuple(_load_fold(path,item) for item in manifest["folds"]))

def required_inference_features(bundle: NeuralSurvivalBundle) -> tuple[str,...]: return tuple(dict.fromkeys(name for fold in bundle.folds for name in fold.raw_input_feature_names))

def _checked_rows(rows: pd.DataFrame,bundle: NeuralSurvivalBundle)->pd.DataFrame:
    if not isinstance(rows,pd.DataFrame) or rows.empty: raise InferenceInputError("inference rows must be a nonempty pandas DataFrame")
    duplicates=rows.columns[rows.columns.duplicated()].tolist()
    if duplicates: raise InferenceInputError("inference rows contain duplicate columns: "+", ".join(map(str,duplicates)))
    features=required_inference_features(bundle); missing=sorted({"prediction_cycle",*features}.difference(rows.columns))
    if missing: raise InferenceInputError("inference rows are missing required columns: "+", ".join(missing))
    forbidden=sorted(FORBIDDEN_INFERENCE_COLUMNS.intersection(rows.columns))
    if forbidden: raise InferenceInputError("normal inference must not include outcome/censor columns: "+", ".join(forbidden))
    unexpected=sorted(str(x) for x in rows.columns if x not in set(features)|{"battery_id","prediction_cycle"})
    if unexpected: raise InferenceInputError("inference rows contain unexpected columns: "+", ".join(unexpected))
    result=rows.copy(); cycle=pd.to_numeric(result.prediction_cycle,errors="coerce")
    if not np.isfinite(cycle).all() or not np.equal(cycle,np.floor(cycle)).all() or (cycle<0).any(): raise InferenceInputError("prediction_cycle must contain finite nonnegative whole cycles")
    for name in features:
        if name=="discharge_profile_type":
            if result[name].isna().any(): raise InferenceInputError("inference feature discharge_profile_type contains missing values")
        else:
            values=pd.to_numeric(result[name],errors="coerce")
            if np.isinf(values).any() or (values.isna().any() and name not in {"ambient_temperature_c","discharge_current_a","cutoff_voltage_v"}): raise InferenceInputError(f"inference feature {name} contains missing, NaN, or infinite values")
            result[name]=values
    result["prediction_cycle"]=cycle.astype("int64"); return result

def _features(rows:pd.DataFrame,fold:FoldRuntime)->torch.Tensor:
    source=rows.loc[:,list(fold.raw_input_feature_names)].copy()
    if hasattr(fold.preprocessor,"input_feature_order"):
        source["battery_id"]=rows.battery_id.astype(str).to_numpy() if "battery_id" in rows else "inference"; source["prediction_cycle"]=rows.prediction_cycle.to_numpy(); source["event_observed"]=False; source["remaining_observed_duration"]=1; source["sample_weight"]=1.0
        for name,value in (("ambient_temperature_c",np.nan),("discharge_profile_type","inference"),("discharge_current_a",np.nan),("cutoff_voltage_v",np.nan)):
            if name not in source: source[name]=value
    transformed=fold.preprocessor.transform(source); array=transformed.loc[:,list(fold.model_feature_names)].to_numpy(dtype=np.float32,copy=True) if isinstance(transformed,pd.DataFrame) else np.asarray(transformed,dtype=np.float32)
    if array.shape!=(len(rows),len(fold.model_feature_names)) or not np.isfinite(array).all(): raise BundleValidationError(f"fold {fold.fold_number} preprocessor produced invalid features")
    return torch.as_tensor(array,dtype=torch.float32)

def _survival_valid(value:torch.Tensor)->None:
    if not torch.isfinite(value).all() or ((value<0)|(value>1)).any() or (value[:,1:]>value[:,:-1]+1e-7).any(): raise RuntimeError("averaged survival must be finite, bounded, and non-increasing")
def _summary(value:torch.Tensor,prefix:str,q25:bool=False)->dict[str,np.ndarray]:
    out={f"{prefix}expected_rul":restricted_expected_rul_from_survival(value).cpu().numpy(),f"{prefix}median_rul":median_rul_from_survival(value).cpu().numpy()}
    if q25: out[f"{prefix}rul_q25"]=q25_rul_from_survival(value).cpu().numpy()
    out.update({f"{prefix}event_probability_{h}":event_probability_by_horizon(value,h).cpu().numpy() for h in HORIZONS}); return out

def run_neural_survival_inference(bundle:NeuralSurvivalBundle,rows:pd.DataFrame,*,include_calibrated_warning:bool=False)->NeuralSurvivalInferenceResult:
    if not isinstance(bundle,NeuralSurvivalBundle): raise TypeError("bundle must be loaded by load_neural_survival_bundle")
    checked=_checked_rows(rows,bundle); curves=[]; warnings=[]
    with torch.no_grad():
        for fold in bundle.folds:
            logits=fold.model(_features(checked,fold)); curves.append(logits_to_survival(logits))
            if include_calibrated_warning: warnings.append(logits_to_survival(logits+fold.calibration_beta))
    fold_survival=torch.stack(curves,dim=1); ensemble=fold_survival.mean(1); _survival_valid(ensemble)
    output=pd.DataFrame({"battery_id":checked.battery_id.astype(str).to_numpy() if "battery_id" in checked else pd.NA,"prediction_cycle":checked.prediction_cycle.to_numpy(),"primary_policy":PRIMARY_INFERENCE_POLICY,"warning_policy":WARNING_POLICY if include_calibrated_warning else pd.NA})
    for name,values in _summary(ensemble,"predicted_",True).items(): output[name]=values
    output["predicted_event_cycle"]=output.prediction_cycle+output.predicted_expected_rul
    expected=restricted_expected_rul_from_survival(fold_survival.reshape(-1,NUMBER_OF_INTERVALS)).reshape(len(checked),5).cpu().numpy(); median=median_rul_from_survival(fold_survival.reshape(-1,NUMBER_OF_INTERVALS)).reshape(len(checked),5).cpu().numpy()
    output["expected_rul_model_mean"]=expected.mean(1); output["expected_rul_model_std"]=expected.std(1); output["expected_rul_model_min"]=expected.min(1); output["expected_rul_model_max"]=expected.max(1); output["median_rul_model_min"]=median.min(1); output["median_rul_model_max"]=median.max(1); output["model_spread_label"]="model_disagreement_not_confidence_interval"
    warning_array=None
    if include_calibrated_warning:
        warning=torch.stack(warnings,dim=1).mean(1); _survival_valid(warning); warning_array=warning.cpu().numpy()
        for name,values in _summary(warning,"warning_",True).items(): output[name]=values
    return NeuralSurvivalInferenceResult(output.reset_index(drop=True),ensemble.cpu().numpy(),fold_survival.cpu().numpy(),warning_array)

def build_oof_dashboard_predictions(saved_oof:pd.DataFrame,landmarks:pd.DataFrame)->pd.DataFrame:
    """Format saved honest OOF values only after exact key-set validation."""
    missing_oof=sorted(OOF_REQUIRED_COLUMNS.difference(saved_oof.columns)); missing_landmarks=sorted(LANDMARK_OOF_COLUMNS.difference(landmarks.columns))
    if missing_oof: raise ValueError("saved OOF predictions are missing required columns: "+", ".join(missing_oof))
    if missing_landmarks: raise ValueError("survival landmark dataset is missing required columns: "+", ".join(missing_landmarks))
    for label,frame in (("saved OOF predictions",saved_oof),("survival landmark dataset",landmarks)):
        if frame.duplicated(list(OOF_KEYS)).any(): raise ValueError(f"{label} contains duplicate battery_id/prediction_cycle keys")
    if len(saved_oof)!=len(landmarks): raise ValueError("saved OOF predictions and survival landmark dataset have different row counts")
    oof_keys=set(map(tuple,saved_oof.loc[:,OOF_KEYS].astype({"battery_id":str}).to_numpy())); landmark_keys=set(map(tuple,landmarks.loc[:,OOF_KEYS].astype({"battery_id":str}).to_numpy()))
    if oof_keys-landmark_keys: raise ValueError("an OOF key has no survival landmark row")
    if landmark_keys-oof_keys: raise ValueError("a survival landmark key has no OOF prediction")
    fold_counts=saved_oof.assign(battery_id=saved_oof.battery_id.astype(str)).groupby("battery_id").fold_number.nunique()
    if (fold_counts!=1).any(): raise ValueError("battery fold assignment is not constant in saved OOF predictions")
    context=landmarks.loc[:,["battery_id","prediction_cycle","event_cycle","endpoint_definition","validation_rule"]].copy(); context.battery_id=context.battery_id.astype(str); source=saved_oof.copy(); source.battery_id=source.battery_id.astype(str)
    merged=source.merge(context,on=list(OOF_KEYS),how="inner",validate="one_to_one"); observed=merged.event_observed.astype(bool)
    actual_rul=pd.Series(pd.NA,index=merged.index,dtype="Float64"); actual_rul.loc[observed]=merged.loc[observed,"remaining_observed_duration"].astype(float); actual_event=pd.Series(pd.NA,index=merged.index,dtype="Int64"); actual_event.loc[observed]=merged.loc[observed,"event_cycle"].astype("Int64")
    out=pd.DataFrame({"battery_id":merged.battery_id,"prediction_cycle":merged.prediction_cycle.astype("int64"),"fold_number":merged.fold_number.astype("int64"),"event_observed":observed,"actual_event_cycle":actual_event,"actual_rul":actual_rul,"predicted_expected_rul":merged.predicted_restricted_expected_rul,"predicted_median_rul":merged.predicted_median_rul,"predicted_event_cycle_expected":merged.prediction_cycle+merged.predicted_restricted_expected_rul,"predicted_event_cycle_median":merged.prediction_cycle+merged.predicted_median_rul,**{f"event_probability_{h}":merged[f"event_probability_{h}"] for h in HORIZONS},"absolute_expected_rul_error":pd.Series(pd.NA,index=merged.index,dtype="Float64"),"signed_expected_rul_error":pd.Series(pd.NA,index=merged.index,dtype="Float64"),"endpoint_definition":merged.endpoint_definition,"validation_rule":merged.validation_rule,"prediction_source":"outer_fold_oof"})
    out.loc[observed,"signed_expected_rul_error"]=out.loc[observed,"predicted_expected_rul"].astype(float)-out.loc[observed,"actual_rul"].astype(float); out.loc[observed,"absolute_expected_rul_error"]=out.loc[observed,"signed_expected_rul_error"].abs(); return out.loc[:,OOF_DASHBOARD_COLUMNS]

def infer_from_bundle_path(bundle_directory:Path,rows:pd.DataFrame,*,include_calibrated_warning:bool=False)->NeuralSurvivalInferenceResult: return run_neural_survival_inference(load_neural_survival_bundle(bundle_directory),rows,include_calibrated_warning=include_calibrated_warning)
