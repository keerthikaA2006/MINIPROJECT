"""Fit version-2 domain references and calibrate stability on matched validation pairs."""
import argparse
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.dataset import assert_disjoint
from src.modeling import prepare_data, read_feature_csv, validate_feature_frame
from src.inference import validate_bundle
from src.reliability import (fit_domain_reference, fit_class_conditional_domain_references,
    calibrate_domain_threshold, calibrate_class_conditional_thresholds, calibrated_quantile)
from src.artifacts import check_outputs, write_artifacts, csv_bytes, model_bytes


def matched_validation_pairs(clean, noisy, names):
    validate_feature_frame(clean, names)
    validate_feature_frame(noisy, names)
    required = {"audio_file_name", "split", "variant"}
    if not required <= set(clean) or not required <= set(noisy):
        raise ValueError("Matched validation pairs require identity, split and variant metadata")
    if set(clean.split) != {"validation"} or set(noisy.split) != {"validation"}:
        raise ValueError("Stability pairs must come only from validation")
    if set(clean.variant) != {"clean"} or set(noisy.variant) != {"20db"} or "noise_snr_db" not in noisy or not (noisy.noise_snr_db == 20).all():
        raise ValueError("Expected clean and 20-dB validation counterparts")
    if clean.audio_file_name.isna().any() or noisy.audio_file_name.isna().any() or clean.audio_file_name.duplicated().any() or noisy.audio_file_name.duplicated().any():
        raise ValueError("Duplicate/missing matched-pair identifiers")
    if not set(noisy.audio_file_name) <= set(clean.audio_file_name):
        raise ValueError("Noisy validation recording has no exact clean match")
    ordered = sorted(noisy.audio_file_name.astype(str))
    clean = clean.set_index("audio_file_name").loc[ordered].reset_index()
    noisy = noisy.set_index("audio_file_name").loc[ordered].reset_index()
    for field in ("label", "split", "speaker_id", "system_id", "audio_path"):
        if field in clean and field in noisy and not np.array_equal(clean[field].to_numpy(), noisy[field].to_numpy()):
            raise ValueError(f"Conflicting {field} in matched validation pairs")
    if set(clean.label) != {0, 1}:
        raise ValueError("Matched validation pairs must represent both classes")
    return clean, noisy


def calibrate(bundle, train_csv, validation_csv, quantile=.95, clean_csv=None, noisy_csv=None, stability_quantile=.95):
    validate_bundle(bundle)
    for path, key in ((train_csv, "training_csv_sha256"), (validation_csv, "validation_csv_sha256")):
        if key in bundle and hashlib.sha256(Path(path).read_bytes()).hexdigest() != bundle[key]:
            raise ValueError("Calibration CSV differs from the file used for training/model selection")
    train, validation = read_feature_csv(train_csv), read_feature_csv(validation_csv)
    assert_disjoint(train, validation)
    if "split" not in train or "split" not in validation or set(train.split) != {"train"} or set(validation.split) != {"validation"}:
        raise ValueError("Calibration requires train and validation splits")
    for frame, key in ((train, "training_recordings"), (validation, "validation_recordings")):
        if key in bundle and set(frame.audio_file_name) != set(bundle[key]):
            raise ValueError("Calibration recording provenance mismatch")
    X, y, names = prepare_data(train_csv, bundle["feature_names"])
    V, vy, _ = prepare_data(validation_csv, names)
    reference = fit_domain_reference(X, names)
    references = fit_class_conditional_domain_references(X, y, names)
    global_limit = calibrate_domain_threshold(V, reference, quantile, names)
    limits = calibrate_class_conditional_thresholds(V, vy, references, quantile, names)
    if (clean_csv is None) != (noisy_csv is None):
        raise ValueError("Supply both matched clean and noisy CSV paths")
    if clean_csv is None:
        if "variant" not in validation:
            raise ValueError("Validation variants or explicit matched-pair CSVs are required")
        clean, noisy = validation[validation.variant == "clean"].copy(), validation[validation.variant == "20db"].copy()
    else:
        clean, noisy = read_feature_csv(clean_csv), read_feature_csv(noisy_csv)
    clean, noisy = matched_validation_pairs(clean, noisy, names)
    if not set(clean.audio_file_name) <= set(validation.audio_file_name):
        raise ValueError("Matched pairs must belong to the model validation partition")
    # Verify explicit pair rows against the validation features used for model selection.
    for pair_frame in (clean, noisy):
        for row in pair_frame.to_dict("records"):
            match = validation[(validation.audio_file_name == row["audio_file_name"]) & (validation.variant == row["variant"])]
            if len(match) != 1 or int(match.label.iloc[0]) != int(row["label"]) or not np.allclose(match[names].to_numpy(float)[0], [row[n] for n in names], rtol=1e-10, atol=1e-12):
                raise ValueError("Matched pair differs from the model-selection validation features")
    clean_scores = bundle["model"].predict_proba(clean[names].to_numpy(float))[:, 1]
    noisy_scores = bundle["model"].predict_proba(noisy[names].to_numpy(float))[:, 1]
    changes = np.abs(noisy_scores - clean_scores)
    stability_limit = calibrated_quantile(changes, stability_quantile)
    measurements = pd.DataFrame({"audio_file_name": clean.audio_file_name.to_numpy(),
        "label": clean.label.to_numpy(), "clean_spoof_probability": clean_scores,
        "noisy_spoof_probability": noisy_scores, "maximum_probability_variation": changes})
    result = dict(bundle)
    result["reliability"] = {"version": 2, "domain_reference": reference,
        "domain_threshold": float(global_limit), "domain_quantile": float(quantile),
        "stability_threshold": float(stability_limit), "stability_quantile": float(stability_quantile),
        "class_domain_references": references, "class_domain_thresholds": limits,
        "class_domain_quantile": float(quantile), "stability_pair_count": int(len(clean)),
        "stability_recording_count": int(len(clean)), "stability_method": "matched_validation_clean_20db_probability_difference"}
    validate_bundle(result, require_reliability=True)
    return result, measurements


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/best_model.joblib")
    p.add_argument("--train-csv", default="data/features/train_features.csv")
    p.add_argument("--validation-csv", default="data/features/validation_features.csv")
    p.add_argument("--clean-validation-csv")
    p.add_argument("--noisy-validation-csv")
    p.add_argument("--output", default="models/reliability_model_v2.joblib")
    p.add_argument("--measurements-output", default="reports/stability_calibration_v2.csv")
    p.add_argument("--domain-quantile", type=float, default=.95)
    p.add_argument("--stability-quantile", type=float, default=.95)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    inputs = [a.model, a.train_csv, a.validation_csv] + [x for x in (a.clean_validation_csv, a.noisy_validation_csv) if x]
    check_outputs([a.output, a.measurements_output], a.overwrite, inputs)
    original = joblib.load(a.model)
    before = joblib.hash(original)
    bundle, measurements = calibrate(original, a.train_csv, a.validation_csv, a.domain_quantile,
                                     a.clean_validation_csv, a.noisy_validation_csv, a.stability_quantile)
    if joblib.hash(original) != before or bundle["model"] is not original["model"]:
        raise RuntimeError("Calibration unexpectedly changed the original classifier bundle")
    write_artifacts({a.output: model_bytes(bundle), a.measurements_output: csv_bytes(measurements)}, a.overwrite, inputs)
    train, validation = read_feature_csv(a.train_csv), read_feature_csv(a.validation_csv)
    for name, frame in (("Training", train), ("Validation", validation)):
        print(f"{name} total: {len(frame)}; bonafide: {int((frame.label == 0).sum())}; spoof: {int((frame.label == 1).sum())}")
    r = bundle["reliability"]
    print(f"Global threshold: {r['domain_threshold']:.6f}; quantile: {r['domain_quantile']}")
    print(f"Stability matched-pair count: {len(measurements)}")
    print(f"Stability threshold: {r['stability_threshold']:.6f}; quantile: {r['stability_quantile']}")
    print(f"Bonafide threshold: {r['class_domain_thresholds']['bonafide']:.6f}")
    print(f"Spoof threshold: {r['class_domain_thresholds']['spoof']:.6f}")
    print(f"Class-domain quantile: {r['class_domain_quantile']}; bundle version: {r['version']}")
    print(f"Output path: {a.output}\nClassifier was not retrained; original bundle unchanged.")


if __name__ == "__main__":
    main()
