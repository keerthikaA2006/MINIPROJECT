import copy
import numpy as np
import pytest
from src.reliability import *
from src.modeling import validate_feature_frame


def test_global_reference_and_quantile(numeric_tables):
    X,y,names=validate_feature_frame(numeric_tables["train"])
    V,_,_=validate_feature_frame(numeric_tables["validation"])
    old=X.copy()
    ref=fit_domain_reference(X,names)
    distances=[domain_distance(row,ref,names) for row in V]
    assert calibrate_domain_threshold(V,ref,.95,names)==pytest.approx(np.quantile(distances,.95))
    assert domain_distance(ref["mean"]+ref["scale"]*ref["location"],ref)==pytest.approx(0)
    np.testing.assert_array_equal(X,old)


def test_true_class_rows_and_label_dependent_thresholds(numeric_tables):
    X,y,names=validate_feature_frame(numeric_tables["train"])
    V,vy,_=validate_feature_frame(numeric_tables["validation"])
    refs=fit_class_conditional_domain_references(X,y,names)
    np.testing.assert_allclose(refs["bonafide"]["mean"],X[y==0].mean(axis=0))
    np.testing.assert_allclose(refs["spoof"]["mean"],X[y==1].mean(axis=0))
    limits=calibrate_class_conditional_thresholds(V,vy,refs,.95,names)
    changed=calibrate_class_conditional_thresholds(V,1-vy,refs,.95,names)
    for label,name in CLASS_NAMES.items():
        assert limits[name]==pytest.approx(np.quantile([domain_distance(row,refs[name]) for row in V[vy==label]],.95))
        assert limits[name]!=pytest.approx(changed[name])


@pytest.mark.parametrize("problem", ["shape","nan","scale","precision","order","missing"])
def test_malformed_reference_rejected(reliable_bundle,problem):
    ref=copy.deepcopy(reliable_bundle["reliability"]["domain_reference"])
    names=ref["feature_names"].copy()
    if problem=="shape": ref["mean"]=np.zeros(2)
    if problem=="nan": ref["location"][0]=np.nan
    if problem=="scale": ref["scale"][0]=0
    if problem=="precision": ref["precision"]=-np.eye(39)
    if problem=="order": ref["feature_names"]=names[::-1]
    if problem=="missing": del ref["precision"]
    with pytest.raises(ValueError): validate_reference(ref,names)


@pytest.mark.parametrize("q", [0,1,-1,np.nan,np.inf])
def test_invalid_quantiles(q):
    with pytest.raises(ValueError): calibrated_quantile([1,2,3],q)


def test_class_scalar_types_and_normalization(reliable_bundle,numeric_tables):
    r=reliable_bundle["reliability"]
    X,y,names=validate_feature_frame(numeric_tables["test"])
    result=assess_class_conditional_domain_reliability(X[0],int(y[0]),r["class_domain_references"],r["class_domain_thresholds"])
    assert all(type(v) in (str,float,int,bool) for v in result.values())
    assert result["bonafide_normalized_distance"]==pytest.approx(result["bonafide_class_distance"]/30)
    with pytest.raises(ValueError):
        assess_class_conditional_domain_reliability(X[0],.5,r["class_domain_references"],r["class_domain_thresholds"])
