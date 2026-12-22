from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from .feature_extraction import feature_names, FEATURE_VERSION
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

META = {"split", "speaker_id", "audio_file_name", "system_id", "key", "label",
        "label_name", "noise_snr_db", "source_csv", "audio_path", "variant", "feature_version", "attack_id", "noise_seed", "source_id"}
RANDOM_SEED = 42


def validate_labels(series):
    values = pd.Series(series)
    if np.iscomplexobj(values.to_numpy()):
        raise ValueError("Labels must be real binary values")
    if values.empty or values.ndim != 1 or any(isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError("Labels must be non-empty binary numeric values; Boolean labels are invalid")
    try:
        labels = pd.to_numeric(values, errors="raise").to_numpy(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Labels must be strictly parseable numeric 0 or 1") from exc
    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be finite values exactly equal to 0 or 1")
    return labels.astype(int)


def validate_feature_frame(data, ordered_features=None):
    if not isinstance(data, pd.DataFrame) or data.empty or data.columns.duplicated().any():
        raise ValueError("Expected a non-empty table with unique columns")
    if "label" not in data:
        raise ValueError("Missing label column")
    names = list(ordered_features) if ordered_features is not None else feature_names()
    if names != feature_names() or set(data.columns) - META != set(names):
        raise ValueError("Expected exactly the canonical 39-feature schema plus known metadata")
    if "feature_version" in data and not (data.feature_version == FEATURE_VERSION).all():
        raise ValueError("Feature version mismatch; regenerate feature CSVs")
    if any(np.iscomplexobj(data[name].to_numpy()) for name in names):
        raise ValueError("Features must be real numeric values")
    try:
        X = data[names].apply(pd.to_numeric, errors="raise").to_numpy(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Features must be strictly numeric") from exc
    if not np.isfinite(X).all():
        raise ValueError("Features must be finite")
    return X, validate_labels(data["label"]), names


def read_feature_csv(csv_path):
    import csv
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle), [])
    if len(header) != len(set(header)):
        raise ValueError("Duplicate CSV columns")
    return pd.read_csv(csv_path)


def prepare_data(csv_path, ordered_features=None):
    return validate_feature_frame(read_feature_csv(csv_path), ordered_features)


def validate_training_arrays(X, y):
    from .validation import finite_array
    X = finite_array(X, 2, "Training features")
    y = validate_labels(y)
    if X.shape[0] != y.size or set(y) != {0, 1}:
        raise ValueError("Training requires matching rows and both binary classes")
    return X, y


def train_logistic_regression(X, y):
    X, y = validate_training_arrays(X, y)
    return Pipeline([("scale", StandardScaler()),
                     ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000,
                                                       random_state=RANDOM_SEED))]).fit(X, y)


def train_random_forest(X, y):
    X, y = validate_training_arrays(X, y)
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_SEED).fit(X, y)


def evaluate_binary(y_true, y_score, threshold=.5):
    from .validation import finite_array, scalar
    y_true = validate_labels(y_true)
    y_score = finite_array(y_score, 1, "Probability scores")
    threshold = scalar(threshold, "Decision threshold", 0, 1)
    if y_true.size != y_score.size or set(y_true) != {0, 1} or np.any((y_score < 0) | (y_score > 1)):
        raise ValueError("Binary metrics require both classes and matching probabilities in [0, 1]")
    predicted = (y_score >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    idx = int(np.argmin(abs(fpr - fnr)))
    return {"accuracy": float(accuracy_score(y_true, predicted)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_score)), "eer": float((fpr[idx] + fnr[idx]) / 2),
            "tn": int(((y_true == 0) & (predicted == 0)).sum()),
            "fp": int(((y_true == 0) & (predicted == 1)).sum()),
            "fn": int(((y_true == 1) & (predicted == 0)).sum()),
            "tp": int(((y_true == 1) & (predicted == 1)).sum())}
