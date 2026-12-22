import joblib
import numpy as np
import pandas as pd
import pytest
from scripts.train_baselines import select_threshold


def test_threshold_tie_prefers_smallest_candidate():
    assert select_threshold([1,0,0,1],np.array([.1,.2,.3,.4]))==.1


def test_training_cli_selection_and_overwrite(paired_csvs,tmp_path,run_cli):
    model,metrics=tmp_path/"model.joblib",tmp_path/"metrics.csv"
    args=["--train-csv",paired_csvs["train"],"--validation-csv",paired_csvs["validation"],"--model-output",model,"--metrics-output",metrics]
    run_cli("scripts.train_baselines",*args)
    data=pd.read_csv(metrics)
    best=max(data.to_dict("records"),key=lambda row:(row["f1"],row["roc_auc"]))
    bundle=joblib.load(model)
    assert bundle["model_name"]==best["model"] and bundle["threshold"]==pytest.approx(best["threshold"])
    assert len(bundle["feature_names"])==39
    before=model.read_bytes(),metrics.read_bytes()
    with pytest.raises(FileExistsError): run_cli("scripts.train_baselines",*args)
    assert before==(model.read_bytes(),metrics.read_bytes())


def test_training_rejects_overlap(paired_csvs,tmp_path,run_cli):
    with pytest.raises(ValueError,match="overlap"):
        run_cli("scripts.train_baselines","--train-csv",paired_csvs["train"],"--validation-csv",paired_csvs["train"],
                "--model-output",tmp_path/"model.joblib","--metrics-output",tmp_path/"metrics.csv")
    assert not (tmp_path/"model.joblib").exists()
