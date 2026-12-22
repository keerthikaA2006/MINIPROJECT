import joblib
import numpy as np
import pandas as pd
import pytest
from scripts.calibrate_reliability import calibrate,matched_validation_pairs
from src.feature_extraction import feature_names


def test_matched_calibration_preserves_bundle_and_uses_pairs(classifier_bundle,paired_csvs,monkeypatch):
    from sklearn.linear_model import LogisticRegression
    def forbidden(*args,**kwargs): raise AssertionError("Classifier must not be retrained")
    monkeypatch.setattr(LogisticRegression,"fit",forbidden)
    before=joblib.hash(classifier_bundle)
    result,measurements=calibrate(classifier_bundle,paired_csvs["train"],paired_csvs["validation"],
        clean_csv=paired_csvs["clean"],noisy_csv=paired_csvs["noisy"])
    r=result["reliability"]
    assert r["version"]==2 and r["stability_pair_count"]==10
    assert r["stability_threshold"]==pytest.approx(np.quantile(abs(measurements.noisy_spoof_probability-measurements.clean_spoof_probability),.95))
    assert result["model"] is classifier_bundle["model"]
    assert joblib.hash(classifier_bundle)==before
    for key in classifier_bundle: assert result[key] is classifier_bundle[key]
    for key in ("domain_threshold","stability_threshold"):
        assert type(r[key]) is float and np.isfinite(r[key]) and r[key]>0
    assert set(r["class_domain_references"])==set(r["class_domain_thresholds"])=={"bonafide","spoof"}


@pytest.mark.parametrize("problem", ["duplicate","unmatched","label","test_split","wrong_snr"])
def test_pair_mismatch_rejected(paired_csvs,problem):
    clean,noisy=pd.read_csv(paired_csvs["clean"]),pd.read_csv(paired_csvs["noisy"])
    if problem=="duplicate": noisy=pd.concat([noisy,noisy.iloc[:1]])
    if problem=="unmatched": noisy.loc[0,"audio_file_name"]="unknown"
    if problem=="label": noisy.loc[0,"label"]=1-int(noisy.loc[0,"label"])
    if problem=="test_split": noisy["split"]="test"
    if problem=="wrong_snr": noisy["noise_snr_db"]=30
    with pytest.raises(ValueError): matched_validation_pairs(clean,noisy,feature_names())


def test_calibration_cli_is_atomic_and_protected(classifier_bundle,paired_csvs,tmp_path,run_cli):
    model=tmp_path/"input.joblib"
    joblib.dump(classifier_bundle,model)
    output,measurements=tmp_path/"v2.joblib",tmp_path/"pairs.csv"
    args=["--model",model,"--train-csv",paired_csvs["train"],"--validation-csv",paired_csvs["validation"],
          "--output",output,"--measurements-output",measurements]
    run_cli("scripts.calibrate_reliability",*args)
    assert joblib.load(output)["reliability"]["version"]==2
    before=output.read_bytes()
    with pytest.raises(FileExistsError): run_cli("scripts.calibrate_reliability",*args)
    assert output.read_bytes()==before
