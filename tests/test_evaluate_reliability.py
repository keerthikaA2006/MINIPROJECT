import joblib
import numpy as np
import pandas as pd
import pytest
from src.evaluation import evaluate_reliability,selective_metrics,POLICIES,DECISION_COLUMNS


def test_exact_policies_columns_and_no_perturbations(reliable_bundle,paired_csvs,monkeypatch):
    import src.inference
    def forbidden(*args,**kwargs): raise AssertionError("CSV evaluation cannot perturb waveforms")
    monkeypatch.setattr(src.inference,"measure_stability",forbidden)
    before=joblib.hash(reliable_bundle),paired_csvs["test"].read_bytes()
    metrics,decisions=evaluate_reliability(reliable_bundle,paired_csvs["test"])
    assert tuple(metrics.policy)==POLICIES and tuple(decisions.columns)==DECISION_COLUMNS
    assert np.isfinite(metrics.select_dtypes(include="number").to_numpy()).all()
    assert decisions.classifier_only_accepted.all()
    assert before==(joblib.hash(reliable_bundle),paired_csvs["test"].read_bytes())


@pytest.mark.parametrize("labels,predicted,accepted", [([0,1],[0,1],[False,False]),([0,1],[0,1],[True,True]),([0,1],[1,0],[False,False])])
def test_zero_denominators_are_finite(labels,predicted,accepted):
    result=selective_metrics(labels,predicted,accepted,"example")
    assert all(type(v) in (int,float) and np.isfinite(v) for k,v in result.items() if k!="policy")
    if not any(accepted): assert result["selective_accuracy"]==result["selective_error_rate"]==0.


def test_reliability_cli_exact_message_and_atomic_failures(reliable_bundle,paired_csvs,tmp_path,run_cli,capsys):
    model=tmp_path/"model.joblib"
    joblib.dump(reliable_bundle,model)
    metrics,decisions=tmp_path/"metrics.csv",tmp_path/"decisions.csv"
    args=["--model",model,"--test-csv",paired_csvs["test"],"--metrics-output",metrics,"--decisions-output",decisions]
    run_cli("scripts.evaluate_reliability",*args)
    assert "Perturbation stability is not evaluated from feature CSVs." in capsys.readouterr().out.splitlines()
    before=metrics.read_bytes(),decisions.read_bytes()
    with pytest.raises(FileExistsError): run_cli("scripts.evaluate_reliability",*args)
    assert before==(metrics.read_bytes(),decisions.read_bytes())
    bad=pd.read_csv(paired_csvs["test"])
    bad["label"]=bad["label"].astype(float)
    bad.loc[0,"label"]=.5
    bad.to_csv(paired_csvs["test"],index=False)
    with pytest.raises(ValueError): run_cli("scripts.evaluate_reliability",*args,"--overwrite")
    assert before==(metrics.read_bytes(),decisions.read_bytes())


def test_empty_selective_counts_are_zero():
    result=selective_metrics([],[],[],"empty")
    assert all(value==0 and type(value) in (int,float) for key,value in result.items() if key!="policy")
