import numpy as np
import pandas as pd
import pytest
from src.modeling import *
from src.feature_extraction import feature_names


@pytest.mark.parametrize("labels", [[True,False],[0,True],[0,.5],[0,np.nan],[0,np.inf],[0,-1],[0,2],["bonafide","spoof"],["0","1x"],[0,1+2j],[]])
def test_labels_strict(labels):
    with pytest.raises(ValueError):
        validate_labels(labels)


def test_numeric_string_labels():
    np.testing.assert_array_equal(validate_labels(["0","1.0"]),[0,1])


@pytest.mark.parametrize("change", ["missing_label","missing_feature","nan","infinity","nonnumeric","duplicate"])
def test_schema_rejections(numeric_tables,change):
    frame = numeric_tables["train"].copy()
    if change == "missing_label": frame=frame.drop(columns="label")
    elif change == "missing_feature": frame=frame.drop(columns=feature_names()[0])
    elif change == "duplicate": frame=pd.concat([frame,frame[[feature_names()[0]]]],axis=1)
    else:
        frame[feature_names()[0]]=frame[feature_names()[0]].astype(object)
        frame.loc[0,feature_names()[0]]={"nan":np.nan,"infinity":np.inf,"nonnumeric":"oops"}[change]
    with pytest.raises(ValueError): validate_feature_frame(frame)


def test_csv_column_order_does_not_change_model_input(tmp_path,numeric_tables):
    data=numeric_tables["train"]
    p=tmp_path/"reversed.csv"
    data[data.columns[::-1]].to_csv(p,index=False)
    X,y,names=prepare_data(p)
    assert names==feature_names()
    np.testing.assert_allclose(X,data[names].to_numpy())


@pytest.mark.parametrize("train", [train_logistic_regression,train_random_forest])
def test_training_is_deterministic_and_immutable(numeric_tables,train):
    X,y,_=validate_feature_frame(numeric_tables["train"])
    original=X.copy()
    a,b=train(X,y),train(X,y)
    np.testing.assert_allclose(a.predict_proba(X),b.predict_proba(X))
    np.testing.assert_array_equal(X,original)
    assert list(a.classes_)==[0,1]


def test_binary_metrics_and_types():
    result=evaluate_binary([0,0,1,1],[.1,.7,.2,.9],.5)
    assert result["tn"]==result["fp"]==result["fn"]==result["tp"]==1
    assert result["accuracy"]==result["precision"]==result["recall"]==result["f1"]==.5
    assert result["roc_auc"]==.75
    assert all(type(v) in (float,int) and np.isfinite(v) for v in result.values())


@pytest.mark.parametrize("labels,scores,threshold", [([0,0],[.1,.2],.5),([0,1],[.1],.5),([0,1],[np.nan,.5],.5),([0,1],[.1,1.1],.5),([0,1],[.1,.5],np.inf)])
def test_invalid_metrics(labels,scores,threshold):
    with pytest.raises(ValueError): evaluate_binary(labels,scores,threshold)
