import subprocess
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from scipy.special import expit
from src.dataset import assert_disjoint
from src.feature_extraction import feature_names, FEATURE_VERSION, analyze_frame
from src.preprocessing import resample_linear
from src.inference import (predict_recording_with_reliability, explain_features, score_segments,
                           measure_stability, validate_bundle)
from src.modeling import prepare_data, train_logistic_regression
from src.evaluation import selective_metrics
from scripts.calibrate_reliability import calibrate
from scripts.evaluate_model import evaluate
from scripts.train_baselines import select_threshold

ROOT = Path(__file__).resolve().parents[1]


def run_module(module, *args):
    result = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    paths = {}
    for split in ("train", "validation", "test"):
        audio = root / split
        audio.mkdir()
        lines = []
        for index in range(8):
            label = index % 2
            key = f"{split}_{index}"
            rng = np.random.default_rng(index + {"train": 0, "validation": 50, "test": 100}[split])
            t = np.arange(1600) / 16000
            x = .2 * np.sin(2 * np.pi * (180 + index * 30) * t) + rng.normal(0, .002 + label * .04, len(t))
            sf.write(audio / (key + ".flac"), x, 16000)
            lines.append(f"speaker{index} {key} - {'A01' if label else '-'} {'spoof' if label else 'bonafide'}")
        protocol = root / (split + ".txt")
        protocol.write_text("\n".join(lines))
        paths[split] = root / (split + ".csv")
        run_module("scripts.generate_features", "--protocol", protocol, "--audio-dir", audio,
                   "--split", split, "--output", paths[split], "--per-class", 4,
                   "--augment-per-class", 0 if split == "test" else 2)
    model = root / "model.joblib"
    run_module("scripts.train_baselines", "--train-csv", paths["train"], "--validation-csv", paths["validation"],
               "--model-output", model, "--metrics-output", root / "validation_metrics.csv")
    reliability = root / "reliability.joblib"
    run_module("scripts.calibrate_reliability", "--model", model, "--train-csv", paths["train"],
               "--validation-csv", paths["validation"], "--output", reliability,
               "--measurements-output", root / "stability.csv")
    return root, paths, joblib.load(reliability)


def test_complete_pipeline(rebuilt):
    root, paths, bundle = rebuilt
    assert bundle["reliability"]["stability_recording_count"] == 4
    measurements = pd.read_csv(root / "stability.csv")
    assert bundle["reliability"]["stability_threshold"] == pytest.approx(np.quantile(measurements.maximum_probability_variation, .95))
    metrics, predictions, reliability = evaluate(bundle, paths["test"], waveforms=True)
    assert len(predictions) == 8 and len(reliability) == 4
    assert metrics.accuracy.between(0, 1).all()
    assert predictions.maximum_probability_variation.notna().all()
    run_module("scripts.evaluate_model", "--model", root / "reliability.joblib", "--test-csv", paths["test"],
               "--metrics-output", root / "metrics" / "test.csv", "--predictions-output", root / "predictions" / "test.csv",
               "--reliability-output", root / "reliability" / "test.csv", "--waveforms")


def test_stability_is_measured_and_silence_abstains(rebuilt):
    _, _, bundle = rebuilt
    x = np.sin(np.arange(2000) * .1) * .2
    result = predict_recording_with_reliability(x, 16000, bundle)
    variation, scores = measure_stability(x, 16000, bundle)
    assert len(scores) == 4
    assert result["maximum_probability_variation"] == variation
    assert variation == pytest.approx(max(abs(s - result["spoof_probability"]) for s in scores.values()))
    silent = predict_recording_with_reliability(np.zeros(1600), 16000, bundle)
    assert silent["final_decision"] == "Uncertain"
    assert set(silent["uncertainty_reasons"]) <= {"outside_training_domain", "unstable_under_perturbation", "outside_predicted_class_domain", "class_reference_disagreement"}


def test_explanation_reconstructs_probability(rebuilt):
    _, paths, bundle = rebuilt
    X, y, names = prepare_data(paths["train"])
    logistic = dict(bundle, model=train_logistic_regression(X, y))
    explanation = explain_features(logistic, X[0])
    assert len(explanation["contributions"]) == 39
    assert expit(explanation["logit"]) == pytest.approx(logistic["model"].predict_proba(X[:1])[0, 1])


def test_segments_cover_tail(rebuilt):
    _, _, bundle = rebuilt
    x = np.sin(np.arange(3900) * .1)
    segments = score_segments(x, 16000, bundle, .1, .075)
    assert segments[0]["start_seconds"] == 0
    assert segments[-1]["end_seconds"] == len(x)/16000
    assert len({r["start_seconds"] for r in segments}) == len(segments)


def test_schema_and_provenance_rejection(rebuilt, tmp_path):
    _, paths, bundle = rebuilt
    data = pd.read_csv(paths["train"])
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint(data, data)
    bad = tmp_path / "bad.csv"
    data.assign(unexpected_metadata=42).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="schema"):
        prepare_data(bad)
    data.assign(feature_version=1).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="version"):
        prepare_data(bad)
    with pytest.raises(ValueError, match="version"):
        validate_bundle(dict(bundle, feature_version=1))
    test = pd.read_csv(paths["test"])
    test.loc[0, "audio_file_name"] = bundle["training_recordings"][0]
    test.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="overlap"):
        evaluate(bundle, bad)


def test_resampling_filters_above_nyquist():
    t = np.arange(48000) / 48000
    high = resample_linear(np.sin(2*np.pi*12000*t), 48000)
    low = resample_linear(np.sin(2*np.pi*1000*t), 48000)
    assert np.std(high[100:-100]) < .01
    assert np.std(low[100:-100]) > .6
    with pytest.raises(ValueError):
        resample_linear([np.nan], 16000)


def test_residual_moments_are_centered():
    frame = np.random.default_rng(1).normal(size=400) + np.linspace(0, 2, 400)
    result = analyze_frame(frame)
    residual = result["residuals"]
    centered = (residual - residual.mean()) / residual.std()
    assert result["residual_skewness"] == pytest.approx(np.mean(centered**3))
    assert result["residual_kurtosis"] == pytest.approx(np.mean(centered**4)-3)


def test_selective_metrics_empty_acceptance():
    result = selective_metrics([0, 1], [0, 0], [False, False], "reject_all")
    assert result["coverage"] == 0
    assert result["selective_accuracy"] == 0.0
    assert result["error_detection_rate"] == 1


def test_threshold_matches_exhaustive_f1():
    from sklearn.metrics import f1_score
    labels = np.array([0, 1, 0, 1, 1, 0])
    scores = np.array([.1, .3, .3, .7, .8, .9])
    chosen = select_threshold(labels, scores)
    assert f1_score(labels, scores >= chosen) == max(f1_score(labels, scores >= t) for t in np.unique(scores))


def test_robustness_cli(rebuilt):
    root, paths, _ = rebuilt
    run_module("scripts.evaluate_robustness", "--model", root / "reliability.joblib",
               "--test-csv", paths["test"], "--output", root / "robustness.csv",
               "--predictions-output", root / "robustness_predictions.csv")
    metrics = pd.read_csv(root / "robustness.csv")
    assert set(metrics.condition) == {"clean", "noise_20db"}
    assert list(metrics["count"]) == [8, 8]


def test_app_renders_complete_result(rebuilt):
    from streamlit.testing.v1 import AppTest
    root, paths, _ = rebuilt
    audio_path = pd.read_csv(paths["test"]).audio_path.iloc[0]
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    source = source.replace('pathlib.Path(__file__).resolve().parent / "models/reliability_model_v2.joblib"',
                            'pathlib.Path(' + repr(str(root / "reliability.joblib")) + ')')
    source = source.replace('upload = st.file_uploader("Upload WAV or FLAC audio", type=["wav", "flac"])',
                            'import io\nupload = io.BytesIO(pathlib.Path(' + repr(audio_path) + ').read_bytes())')
    app = AppTest.from_string(source).run(timeout=30)
    assert not app.exception
    assert not app.error
    assert any(item.value == "Local segment scores" for item in app.subheader)


def test_vectorized_residual_matches_direct_prediction():
    from src.wiener_hopf import compute_prediction_residual
    rng = np.random.default_rng(5)
    x, a = rng.normal(size=400), rng.normal(size=12)
    expected = np.array([x[i] - np.dot(a, x[i-12:i][::-1]) for i in range(12, len(x))])
    np.testing.assert_allclose(compute_prediction_residual(x, a), expected, atol=1e-12)


def test_failed_gates_abstain(rebuilt):
    import copy
    _, _, bundle = rebuilt
    x = np.sin(np.arange(2400) * .11) * .15
    strict = copy.deepcopy(bundle)
    strict["reliability"]["domain_threshold"] = 1e-12
    strict["reliability"]["class_domain_thresholds"] = {"bonafide": 1e-12, "spoof": 1e-12}
    strict["reliability"]["stability_threshold"] = 1e-12
    result = predict_recording_with_reliability(x, 16000, strict)
    assert result["final_decision"] == "Uncertain"
    assert "outside_training_domain" in result["uncertainty_reasons"]
    assert "outside_predicted_class_domain" in result["uncertainty_reasons"]
    if result["maximum_probability_variation"] > 1e-12:
        assert "unstable_under_perturbation" in result["uncertainty_reasons"]


def test_calibration_rejects_changed_features(rebuilt, tmp_path):
    _, paths, bundle = rebuilt
    data = pd.read_csv(paths["validation"])
    data.loc[0, "lpc_1_mean"] += .001
    changed = tmp_path / "changed.csv"
    data.to_csv(changed, index=False)
    with pytest.raises(ValueError, match="differs"):
        calibrate(bundle, paths["train"], changed)


def test_noise_has_requested_snr():
    from src.perturbations import add_noise
    x = .1 * np.sin(np.arange(1000) * .3)
    noisy = add_noise(x, 20)
    snr = 10 * np.log10(np.mean(x*x) / np.mean((noisy-x)**2))
    assert snr == pytest.approx(20)
    np.testing.assert_array_equal(noisy, add_noise(x, 20))
