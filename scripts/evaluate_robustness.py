"""Evaluate paired clean/noisy holdout waveforms without tuning the model."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from src.modeling import evaluate_binary
from src.inference import predict_features, validate_bundle
from src.feature_extraction import extract_recording_features
from src.preprocessing import load_audio_bytes
from src.perturbations import add_noise, recording_seed
from scripts.evaluate_model import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/reliability_model_v2.joblib")
    p.add_argument("--test-csv", default="data/features/final_test_v2_features.csv")
    p.add_argument("--output", default="reports/robustness_metrics.csv")
    p.add_argument("--predictions-output", default="reports/robustness_predictions.csv")
    p.add_argument("--snr-db", type=float, default=20)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    import numpy as np
    if not np.isfinite(a.snr_db):
        raise ValueError("SNR must be finite")
    if Path(a.output).resolve() == Path(a.predictions_output).resolve():
        raise ValueError("Output paths must differ")
    for name in (a.output, a.predictions_output):
        if Path(name).exists() and not a.overwrite:
            raise FileExistsError(name)
    bundle = joblib.load(a.model)
    validate_bundle(bundle, require_reliability=True)
    evaluate(bundle, a.test_csv)  # Enforce holdout provenance and schema before audio access.
    data = pd.read_csv(a.test_csv)
    rows = []
    for index, row in enumerate(data.to_dict("records")):
        x, sr = load_audio_bytes(Path(row["audio_path"]).read_bytes())
        for condition, signal in (("clean", x), (f"noise_{a.snr_db:g}db", add_noise(x, a.snr_db, recording_seed(row["audio_file_name"])))):
            result = predict_features(bundle, extract_recording_features(signal, sr)["features"])
            rows.append(dict(audio_file_name=row["audio_file_name"], true_label=row["label"],
                             condition=condition, spoof_probability=result["spoof_probability"]))
    predictions = pd.DataFrame(rows)
    metrics = pd.DataFrame([dict(condition=condition, count=len(group),
                           **evaluate_binary(group.true_label, group.spoof_probability, bundle["threshold"]))
                           for condition, group in predictions.groupby("condition")])
    from src.artifacts import write_artifacts, csv_bytes
    write_artifacts({a.output: csv_bytes(metrics), a.predictions_output: csv_bytes(predictions)}, a.overwrite,
                    [a.model, a.test_csv])
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
