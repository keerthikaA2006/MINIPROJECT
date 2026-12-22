from __future__ import annotations
import argparse, pathlib, joblib, numpy as np, pandas as pd
from src.modeling import prepare_data, train_logistic_regression, train_random_forest, evaluate_binary


def select_threshold(labels, scores):
    from sklearn.metrics import precision_recall_curve
    from src.modeling import evaluate_binary
    evaluate_binary(labels, scores, .5)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[int(np.argmax(f1))])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="data/features/train_features.csv")
    parser.add_argument("--validation-csv", default="data/features/validation_features.csv")
    parser.add_argument("--model-output", default="models/best_model.joblib")
    parser.add_argument("--metrics-output", default="reports/validation_metrics.csv")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    from src.artifacts import check_outputs, write_artifacts, csv_bytes, model_bytes
    check_outputs([args.model_output, args.metrics_output], args.overwrite, [args.train_csv, args.validation_csv])
    import hashlib, platform
    from importlib.metadata import version
    from src.dataset import assert_disjoint
    from src.feature_extraction import FEATURE_VERSION
    train_data, validation_data = pd.read_csv(args.train_csv), pd.read_csv(args.validation_csv)
    assert_disjoint(train_data, validation_data)
    if set(train_data.split) != {"train"} or set(validation_data.split) != {"validation"}:
        raise ValueError("Training and validation split metadata required")
    X, y, names = prepare_data(args.train_csv)
    validation_X, validation_y, _ = prepare_data(args.validation_csv, names)
    if set(y) != {0, 1} or set(validation_y) != {0, 1}:
        raise ValueError("Both classes are required in training and validation")
    rows, bundles = [], []
    models = (("logistic_regression", train_logistic_regression(X, y)),
              ("random_forest", train_random_forest(X, y)))
    for name, model in models:
        scores = model.predict_proba(validation_X)[:, 1]
        threshold = select_threshold(validation_y, scores)
        metrics = evaluate_binary(validation_y, scores, threshold)
        rows.append({"model": name, "threshold": threshold, **metrics})
        bundles.append({"model": model, "feature_names": names, "model_name": name,
                        "threshold": threshold, "feature_version": FEATURE_VERSION,
                        "training_csv_sha256": hashlib.sha256(pathlib.Path(args.train_csv).read_bytes()).hexdigest(),
                        "validation_csv_sha256": hashlib.sha256(pathlib.Path(args.validation_csv).read_bytes()).hexdigest(),
                        "runtime": {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn", "joblib")}},
                        "training_recordings": sorted(set(train_data.audio_file_name)),
                        "validation_recordings": sorted(set(validation_data.audio_file_name))})
    winner = max(range(len(rows)), key=lambda i: (rows[i]["f1"], rows[i]["roc_auc"]))
    write_artifacts({args.model_output: model_bytes(bundles[winner]),
                     args.metrics_output: csv_bytes(pd.DataFrame(rows))}, args.overwrite,
                     [args.train_csv, args.validation_csv])
    print(pd.DataFrame(rows).to_string(index=False))
    print("Selected:", bundles[winner]["model_name"])


if __name__ == "__main__":
    main()
