"""Read-only production checks plus a saved verification report; no model fitting."""
from pathlib import Path
import hashlib
import json
import tempfile
import os
import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.inference import validate_bundle
from src.modeling import prepare_data
from src.dataset import assert_disjoint


def main():
    root = Path(__file__).resolve().parents[1]
    scratch = root / ".test_runs" / "production_app"
    scratch.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(scratch)
    for key in ("TEMP", "TMP", "TMPDIR"):
        os.environ[key] = str(scratch)
    base = joblib.load(root / "models/best_model.joblib")
    bundle = joblib.load(root / "models/reliability_model_v2.joblib")
    validate_bundle(base)
    validate_bundle(bundle, require_reliability=True)
    assert joblib.hash(base["model"]) == joblib.hash(bundle["model"])
    assert all(joblib.hash(value) == joblib.hash(bundle[key]) for key, value in base.items())
    r = bundle["reliability"]
    limits = {"global": r["domain_threshold"], "stability": r["stability_threshold"], **r["class_domain_thresholds"]}
    assert all(type(v) is float and np.isfinite(v) and v > 0 for v in limits.values())
    assert r["version"] == 2 and len(bundle["feature_names"]) == 39 and r["stability_pair_count"] == 300
    frames = {}
    for name, count in (("train_features",1800),("validation_features",900),("final_test_v2_features",400)):
        path = root / "data/features" / (name + ".csv")
        x,y,names = prepare_data(path)
        assert x.shape == (count,39) and np.bincount(y).tolist() == [count//2,count//2]
        frames[name] = pd.read_csv(path)
    assert_disjoint(*frames.values())
    report_names = ["validation_metrics.csv", "test_metrics.csv", "test_predictions.csv", "reliability_metrics.csv", "reliability_decisions.csv", "stability_calibration_v2.csv", "waveform_test_metrics.csv", "waveform_test_predictions.csv", "waveform_reliability_metrics.csv", "robustness_metrics.csv", "robustness_predictions.csv"]
    for name in report_names:
        frame = pd.read_csv(root / "reports" / name)
        assert len(frame) and np.isfinite(frame.select_dtypes(include="number").to_numpy()).all(), name
    decisions = pd.read_csv(root / "reports/waveform_test_predictions.csv")
    test = frames["final_test_v2_features"].set_index("audio_file_name")
    source = (root / "app.py").read_text(encoding="utf-8")
    source = source.replace('pathlib.Path(__file__).resolve().parent / "models/reliability_model_v2.joblib"', 'pathlib.Path(' + repr(str(root / "models/reliability_model_v2.joblib")) + ')')
    checks = []
    for decision, group in decisions.groupby("final_decision"):
        identity = group.audio_file_name.iloc[0]
        audio = str(test.loc[identity,"audio_path"])
        rendered = source.replace('upload = st.file_uploader("Upload WAV or FLAC audio", type=["wav", "flac"])', 'import io\nupload = io.BytesIO(pathlib.Path(' + repr(audio) + ').read_bytes())')
        app = AppTest.from_string(rendered).run(timeout=60)
        assert not app.exception and not app.error, (decision, list(app.error), list(app.exception))
        assert any(item.value == decision for item in app.header)
        assert any(item.value == "Local segment scores" for item in app.subheader)
        checks.append({"recording":identity,"final_decision":decision,"rendered_without_error":True})
    assert {row["final_decision"] for row in checks} == {"Likely Bonafide","Likely Spoof","Uncertain"}
    initial = AppTest.from_string(source).run(timeout=30)
    assert not initial.exception and not initial.error
    artifacts = {}
    for path in [root / "models/best_model.joblib", root / "models/reliability_model_v2.joblib", *[root / "reports" / n for n in report_names]]:
        artifacts[path.relative_to(root).as_posix()] = {"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    report = {"status":"passed", "bundle_version":2, "feature_count":39, "classifier_unchanged_by_calibration":True, "original_bundle_entries_preserved":True, "thresholds":limits, "stability_pairs":300, "split_counts":{k:len(v) for k,v in frames.items()}, "splits_disjoint":True, "reports_finite":True, "app_initial_render":True, "app_real_audio_checks":checks, "artifacts":artifacts}
    (root / "reports/production_verification.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
