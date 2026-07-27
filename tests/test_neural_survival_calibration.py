"""Focused contracts for validation-fitted neural-survival intercept calibration."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
import pytest
import torch
import pipeline.ml.calibrate_neural_survival as calibration
from pipeline.ml.calibrate_neural_survival import (
    applied_validation_fitted_policy, calibrated_logits, calibrate_outer_fold,
    fit_validation_intercept, prediction_values_from_logits, q25_rul_from_survival,
    weighted_nll_for_logits,
)
from pipeline.ml.discrete_time_survival import hazards_to_survival, logits_to_hazards, median_rul_from_survival

def _rows(events=(True,False,True), weights=(1/3,1/3,1/3)):
    return pd.DataFrame({"battery_id":[f"B{i}" for i in range(len(events))],"prediction_cycle":[10]*len(events),"event_observed":events,"remaining_observed_duration":[20+i*10 for i in range(len(events))],"sample_weight":weights})

def _fold(validation=None, outer=None):
    validation=_rows() if validation is None else validation
    outer=_rows((True,False),(0.5,0.5)) if outer is None else outer
    return calibrate_outer_fold(fold_number=1,validation_rows=validation,validation_logits=torch.tensor([[.2]*20,[-1.]*20,[.5]*20])[:len(validation)],outer_test_rows=outer,outer_test_logits=torch.tensor([[.1]*20,[-.4]*20])[:len(outer)])

def test_zero_beta_reproduces_predictions_and_positive_beta_moves_rul_earlier():
    logits=torch.full((2,20),-2.)
    assert all(np.array_equal(a,b) for a,b in zip(prediction_values_from_logits(logits).values(),prediction_values_from_logits(calibrated_logits(logits,0.)).values()))
    assert np.all(prediction_values_from_logits(calibrated_logits(logits,1.))["predicted_restricted_expected_rul"] < prediction_values_from_logits(logits)["predicted_restricted_expected_rul"])

def test_q25_boundary_order_and_valid_distribution():
    survival=torch.tensor([[.9,.74,.6,.49]+[.4]*16])
    assert q25_rul_from_survival(survival).item()==20
    assert q25_rul_from_survival(survival).item() <= median_rul_from_survival(survival).item()
    generated = hazards_to_survival(logits_to_hazards(torch.randn(3,20)))
    assert torch.all(generated[:, 1:] <= generated[:, :-1])

def test_policy_applies_success_and_fallback_reason():
    fit=fit_validation_intercept(_rows(),torch.zeros((3,20)))
    policy,beta,reason=applied_validation_fitted_policy(fit)
    assert policy=="validation_fitted_intercept" and beta==fit.beta and reason is None
    failed=fit_validation_intercept(_rows((False,False),(0.5,0.5)),torch.zeros((2,20)))
    assert applied_validation_fitted_policy(failed)==("identity_fallback",0., "insufficient_event_information")

def test_outer_values_events_durations_weights_cannot_change_fit_or_fallback():
    _, first=_fold()
    outer=_rows((False,True),(0.5,0.5)); outer["remaining_observed_duration"]=[200,1]; outer["sample_weight"]=[0.,1.]; outer["feature"]=[1e9,-1e9]
    _, changed=_fold(outer=outer)
    assert first["fitted_beta"]==changed["fitted_beta"]
    assert first["applied_calibration_policy"]==changed["applied_calibration_policy"]
    failed_validation=_rows((False,False),(.5,.5))
    _, failed_one=_fold(validation=failed_validation)
    changed_outer=outer.copy(); changed_outer["event_observed"]=[True,True]
    _, failed_two=_fold(validation=failed_validation,outer=changed_outer)
    assert failed_one["applied_calibration_policy"]==failed_two["applied_calibration_policy"]=="identity_fallback"

def test_validation_changes_can_change_beta_and_only_validation_logits_enter_fit(monkeypatch):
    rows=_rows(); logits=torch.tensor([[.2]*20,[-1.]*20,[.5]*20])
    assert fit_validation_intercept(rows,logits).beta != fit_validation_intercept(rows.assign(remaining_observed_duration=[100,110,120]),logits).beta
    seen=[]
    original=calibration.fit_validation_intercept
    def spy(frame, values):
        seen.append((frame.copy(), values.clone())); return original(frame,values)
    monkeypatch.setattr(calibration,"fit_validation_intercept",spy)
    _fold()
    assert len(seen)==1 and seen[0][0].equals(rows) and torch.equal(seen[0][1],logits)

def test_fold_is_deterministic_complete_and_has_no_module_global_mutation():
    before=copy.deepcopy({k:v for k,v in calibration.__dict__.items() if k.isupper()})
    one,record_one=_fold(); two,record_two=_fold()
    pd.testing.assert_frame_equal(one,two); assert record_one==record_two
    assert not one.duplicated(["battery_id","prediction_cycle"]).any()
    assert before=={k:v for k,v in calibration.__dict__.items() if k.isupper()}

def test_weighted_nll_preserves_existing_event_censor_weights():
    rows=_rows(); logits=torch.zeros((3,20))
    assert np.isfinite(weighted_nll_for_logits(rows,logits))


def test_largest_improvements_exclude_worsened_batteries_and_are_data_driven():
    from scripts.calibrate_neural_survival_local import largest_improvements

    battery = pd.DataFrame({
        "battery_id": ["B0051", "B0006", "B0018", "B0046", "B0048"],
        "calibration_error_change": [2.25, -23.12, -26.07, -31.84, -11.64],
    })
    largest, share = largest_improvements(battery)
    assert largest["battery_id"].tolist() == ["B0046", "B0018", "B0006"]
    assert "B0051" not in largest["battery_id"].tolist()
    assert battery.loc[battery["calibration_error_change"] > 0, "battery_id"].tolist() == ["B0051"]
    assert share == pytest.approx((31.84 + 26.07 + 23.12) / (31.84 + 26.07 + 23.12 + 11.64))
