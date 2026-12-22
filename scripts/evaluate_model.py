"""Inference-only binary evaluation; optional full-waveform v2 policy for compatibility."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.modeling import evaluate_binary
from src.inference import validate_bundle, predict_recording_with_reliability
from src.preprocessing import load_audio_bytes
from src.evaluation import load_test_data, evaluate_reliability, selective_metrics
from src.artifacts import check_outputs, write_artifacts, csv_bytes


def evaluate(bundle, test_csv, waveforms=False):
    validate_bundle(bundle, require_reliability=waveforms)
    data, X, y = load_test_data(bundle, test_csv)
    scores = bundle["model"].predict_proba(X)[:, 1]
    metrics = pd.DataFrame([evaluate_binary(y, scores, bundle["threshold"])])
    predicted = (scores >= bundle["threshold"]).astype(int)
    predictions = pd.DataFrame({"audio_file_name": data.audio_file_name, "true_label": y,
                                "predicted_label": predicted, "spoof_probability": scores})
    reliability = pd.DataFrame()
    if "reliability" in bundle:
        reliability, predictions = evaluate_reliability(bundle, test_csv)
    if waveforms:
        decisions, variations = [], []
        if "audio_path" not in data:
            raise ValueError("Waveform evaluation requires source audio_path metadata")
        for index, row in enumerate(data.to_dict("records")):
            signal, rate = load_audio_bytes(Path(row["audio_path"]).read_bytes())
            result = predict_recording_with_reliability(signal, rate, bundle)
            if not np.allclose(result["feature_vector"], X[index], rtol=1e-7, atol=1e-10):
                raise ValueError("Waveform features differ from CSV; regenerate features")
            decisions.append(result["final_decision"])
            variations.append(result["maximum_probability_variation"])
        accepted = np.array([value != "Uncertain" for value in decisions])
        predictions["final_decision"] = decisions
        predictions["maximum_probability_variation"] = variations
        predictions["full_waveform_gate_accepted"] = accepted
        reliability = pd.concat([reliability, pd.DataFrame([selective_metrics(y, predicted, accepted, "full_waveform_gate")])], ignore_index=True)
    return metrics, predictions, reliability


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/best_model.joblib")
    p.add_argument("--test-csv", default="data/features/final_test_v2_features.csv")
    p.add_argument("--metrics-output", default="reports/test_metrics.csv")
    p.add_argument("--predictions-output", default="reports/test_predictions.csv")
    p.add_argument("--reliability-output")
    p.add_argument("--waveforms", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    paths = [a.metrics_output, a.predictions_output] + ([a.reliability_output] if a.reliability_output else [])
    inputs = [a.model, a.test_csv]
    check_outputs(paths, a.overwrite, inputs)
    bundle = joblib.load(a.model)
    before = joblib.hash(bundle)
    metrics, predictions, reliability = evaluate(bundle, a.test_csv, a.waveforms)
    if joblib.hash(bundle) != before:
        raise RuntimeError("Evaluation changed the original bundle")
    outputs = {a.metrics_output: csv_bytes(metrics), a.predictions_output: csv_bytes(predictions)}
    if a.reliability_output:
        if reliability.empty:
            raise ValueError("Reliability output requires a calibrated v2 model")
        outputs[a.reliability_output] = csv_bytes(reliability)
    write_artifacts(outputs, a.overwrite, inputs)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
