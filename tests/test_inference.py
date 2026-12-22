import copy
import joblib
import numpy as np
import pytest
import src.inference as inference
from src.feature_extraction import feature_names


@pytest.mark.parametrize("label", [0,1])
@pytest.mark.parametrize("failed", [(),("global",),("stable",),("support",),("agreement",),("global","stable","support","agreement")])
def test_exact_gate_logic_original_called_once_and_immutable(monkeypatch,reliable_bundle,label,failed):
    original_calls=[]
    vector=np.zeros(39)
    original={"spoof_probability":.8 if label else .2,"bonafide_probability":.2 if label else .8,
        "decision_threshold":.5,"predicted_label":label,"classifier_decision":"Likely Spoof" if label else "Likely Bonafide",
        "feature_vector":vector,"features":dict.fromkeys(feature_names(),0.0),"explanation":None}
    def base(*args):
        original_calls.append(1)
        return dict(original)
    monkeypatch.setattr(inference,"predict_recording",base)
    monkeypatch.setattr(inference,"measure_stability",lambda *args: (.6 if "stable" in failed else .1,{}))
    monkeypatch.setattr(inference,"assess_feature_reliability",lambda *args: {
        "in_domain":"global" not in failed,"predicted_class_supported":"support" not in failed,
        "class_reference_agreement":"agreement" not in failed})
    before=joblib.hash(reliable_bundle)
    signal=np.ones(100)*.1
    result=inference.predict_recording_with_reliability(signal,16000,reliable_bundle)
    expected=[reason for flag,reason in zip(("global","stable","support","agreement"),inference.UNCERTAINTY_EXPLANATIONS) if flag in failed]
    assert original_calls==[1] and result["uncertainty_reasons"]==expected
    assert result["final_decision"]==("Uncertain" if failed else original["classifier_decision"])
    assert result["spoof_probability"]==original["spoof_probability"]
    assert result["decision_threshold"]==.5 and result["feature_vector"] is vector
    assert joblib.hash(reliable_bundle)==before
    np.testing.assert_array_equal(signal,np.ones(100)*.1)


@pytest.mark.parametrize("problem", ["v1","v3","missing","extra_class","negative_limit","nan_limit","wrong_order","zero_stability"])
def test_bad_v2_metadata_rejected(reliable_bundle,problem):
    bundle=copy.deepcopy(reliable_bundle)
    r=bundle["reliability"]
    if problem=="v1": r["version"]=1
    if problem=="v3": r["version"]=3
    if problem=="missing": del r["stability_quantile"]
    if problem=="extra_class": r["class_domain_thresholds"]["other"]=1
    if problem=="negative_limit": r["domain_threshold"]=-1
    if problem=="nan_limit": r["class_domain_thresholds"]["spoof"]=np.nan
    if problem=="wrong_order": r["domain_reference"]["feature_names"]=feature_names()[::-1]
    if problem=="zero_stability": r["stability_threshold"]=0
    with pytest.raises(ValueError): inference.validate_bundle(bundle,True)


def test_exact_explanation_rankings(classifier_bundle,numeric_tables):
    x=numeric_tables["test"][feature_names()].to_numpy()[0]
    before=joblib.hash(classifier_bundle)
    result=inference.explain_features(classifier_bundle,x)
    assert result["logit"]==pytest.approx(float(classifier_bundle["model"].decision_function(x[None,:])[0]))
    assert result["logit"]==pytest.approx(result["intercept"]+sum(result["contributions"].values()))
    assert all(v>0 for n,v in result["toward_spoof"])
    assert all(v<0 for n,v in result["toward_bonafide"])
    assert [v for n,v in result["toward_spoof"]]==sorted([v for n,v in result["toward_spoof"]],reverse=True)
    assert joblib.hash(classifier_bundle)==before


def test_perturbation_order_and_failure(monkeypatch,classifier_bundle):
    from src.perturbations import PERTURBATION_NAMES
    x=np.sin(np.arange(1000)*.1)*.1
    changes,scores=inference.measure_stability(x,16000,classifier_bundle)
    assert tuple(scores)==PERTURBATION_NAMES and type(changes) is float
    variants={name:x.copy() for name in PERTURBATION_NAMES}
    variants["noise_20db"][0]=np.nan
    monkeypatch.setattr(inference,"perturbations",lambda *a: variants)
    with pytest.raises(ValueError,match="noise_20db"):
        inference.measure_stability(x,16000,classifier_bundle,.5)


def test_real_inference_preserves_bundle_and_array(reliable_bundle):
    x=np.sin(np.arange(1500)*.2)*.2
    before=x.copy()
    state=joblib.hash(reliable_bundle)
    result=inference.predict_recording_with_reliability(x,16000,reliable_bundle)
    for key in ("global_distance","global_distance_threshold","maximum_probability_variation","stability_threshold",
        "predicted_class_distance","predicted_class_distance_threshold","bonafide_class_distance","spoof_class_distance",
        "bonafide_normalized_distance","spoof_normalized_distance"):
        assert type(result[key]) is float and np.isfinite(result[key])
    for key in ("stable","in_domain","predicted_class_supported","class_reference_agreement"):
        assert type(result[key]) is bool
    assert type(result["predicted_class_label"]) is type(result["closest_reference_class_label"]) is int
    np.testing.assert_array_equal(x,before)
    assert joblib.hash(reliable_bundle)==state


def test_short_timeline(classifier_bundle):
    rows=inference.score_segments(np.ones(100)*.1,16000,classifier_bundle)
    assert len(rows)==1 and rows[0]["start_seconds"]==0 and rows[0]["end_seconds"]==100/16000
