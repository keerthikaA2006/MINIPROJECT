import joblib
import pandas as pd
import pytest
from scripts.evaluate_model import evaluate


def test_binary_evaluation_works_without_reliability_and_preserves_inputs(classifier_bundle,paired_csvs):
    before=joblib.hash(classifier_bundle),paired_csvs["test"].read_bytes()
    metrics,predictions,reliability=evaluate(classifier_bundle,paired_csvs["test"])
    assert len(metrics)==1 and len(predictions)==20 and reliability.empty
    assert before==(joblib.hash(classifier_bundle),paired_csvs["test"].read_bytes())


def test_binary_cli_protects_both_outputs(classifier_bundle,paired_csvs,tmp_path,run_cli):
    model=tmp_path/"model.joblib"
    joblib.dump(classifier_bundle,model)
    metrics,predictions=tmp_path/"m.csv",tmp_path/"p.csv"
    args=["--model",model,"--test-csv",paired_csvs["test"],"--metrics-output",metrics,"--predictions-output",predictions]
    predictions.write_text("keep")
    with pytest.raises(FileExistsError): run_cli("scripts.evaluate_model",*args)
    assert not metrics.exists() and predictions.read_text()=="keep"
    run_cli("scripts.evaluate_model",*args,"--overwrite")
    assert len(pd.read_csv(predictions))==20
