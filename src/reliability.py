from __future__ import annotations
import numpy as np
from sklearn.covariance import LedoitWolf
from .validation import finite_array, scalar
from .modeling import validate_labels

CLASS_NAMES = {0: "bonafide", 1: "spoof"}
CLASS_KEYS = {"bonafide", "spoof"}


def validate_reference(reference, feature_names=None):
    if not isinstance(reference, dict) or not {"feature_names", "mean", "scale", "location", "precision"} <= reference.keys():
        raise ValueError("Malformed domain reference")
    names = reference["feature_names"]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names) or len(names) != len(set(names)):
        raise ValueError("Invalid reference feature names")
    if feature_names is not None and list(feature_names) != names:
        raise ValueError("Reference feature order mismatch")
    for name in ("mean", "scale", "location"):
        if finite_array(reference[name], 1, name).shape != (len(names),):
            raise ValueError("Reference vector shape mismatch")
    if np.any(np.asarray(reference["scale"]) <= 0):
        raise ValueError("Reference scales must be positive")
    precision = finite_array(reference["precision"], 2, "Precision")
    if precision.shape != (len(names), len(names)) or not np.allclose(precision, precision.T, atol=1e-10):
        raise ValueError("Precision must be a symmetric square matrix")
    if np.linalg.eigvalsh(precision).min() <= 0:
        raise ValueError("Reference precision must be positive definite")
    return names


def fit_domain_reference(X, feature_names):
    values = finite_array(X, 2, "Reference features")
    names = list(feature_names)
    if values.shape[0] < 2 or values.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("Reference needs at least two rows and matching unique feature names")
    mean, scale = values.mean(axis=0), values.std(axis=0)
    scale[scale < 1e-12] = 1.0
    covariance = LedoitWolf().fit((values - mean) / scale)
    result = {"feature_names": names, "mean": mean, "scale": scale,
              "location": covariance.location_, "precision": covariance.precision_}
    validate_reference(result, names)
    return result


def domain_distance(values, reference, feature_names=None):
    names = validate_reference(reference, feature_names)
    vector = finite_array(values, 1, "Feature vector")
    if vector.shape != (len(names),):
        raise ValueError("Feature vector shape mismatch")
    centered = (vector - reference["mean"]) / reference["scale"] - reference["location"]
    squared = float(centered @ reference["precision"] @ centered)
    if not np.isfinite(squared) or squared < -1e-10:
        raise ValueError("Invalid Mahalanobis distance")
    return float(np.sqrt(max(0.0, squared)))


def calibrated_quantile(values, quantile=.95):
    values = finite_array(values, 1, "Calibration distances")
    quantile = scalar(quantile, "Quantile", 0, 1, strict_min=True)
    if quantile == 1:
        raise ValueError("Quantile must be strictly between zero and one")
    return scalar(np.quantile(values, quantile), "Calibrated threshold", 0, strict_min=True)


def calibrate_domain_threshold(X, reference, quantile=.95, feature_names=None):
    values = finite_array(X, 2, "Validation features")
    return calibrated_quantile([domain_distance(row, reference, feature_names) for row in values], quantile)


def assess_domain_reliability(values, reference, threshold, feature_names=None):
    threshold = scalar(threshold, "Domain threshold", 0, strict_min=True)
    distance = domain_distance(values, reference, feature_names)
    return {"global_distance": distance, "global_distance_threshold": threshold,
            "in_domain": bool(distance <= threshold)}


def fit_class_conditional_domain_references(X, labels, feature_names):
    X, labels = finite_array(X, 2, "Reference features"), validate_labels(labels)
    if len(X) != len(labels) or set(labels) != {0, 1}:
        raise ValueError("Class references require matching rows and both true classes")
    return {CLASS_NAMES[label]: fit_domain_reference(X[labels == label], feature_names) for label in (0, 1)}


def calibrate_class_conditional_thresholds(X, labels, references, quantile=.95, feature_names=None):
    X, labels = finite_array(X, 2, "Validation features"), validate_labels(labels)
    if len(X) != len(labels) or set(labels) != {0, 1} or set(references) != CLASS_KEYS:
        raise ValueError("Class calibration requires matching true labels and both references")
    names = validate_reference(references["bonafide"], feature_names)
    validate_reference(references["spoof"], names)
    return {name: calibrate_domain_threshold(X[labels == label], references[name], quantile, names)
            for label, name in CLASS_NAMES.items()}


def assess_class_conditional_domain_reliability(values, predicted_label, references, thresholds):
    if set(references) != CLASS_KEYS or set(thresholds) != CLASS_KEYS:
        raise ValueError("Class dictionaries must contain exactly bonafide and spoof")
    label = int(validate_labels([predicted_label])[0])
    names = validate_reference(references["bonafide"])
    validate_reference(references["spoof"], names)
    limits = {name: scalar(thresholds[name], "Class threshold", 0, strict_min=True) for name in CLASS_NAMES.values()}
    distances = {name: domain_distance(values, references[name], names) for name in CLASS_NAMES.values()}
    normalized = {name: distances[name] / limits[name] for name in distances}
    predicted_name = CLASS_NAMES[label]
    closest = min(normalized, key=normalized.get)
    return {"predicted_class_distance": distances[predicted_name],
            "predicted_class_distance_threshold": limits[predicted_name],
            "predicted_class_supported": bool(distances[predicted_name] <= limits[predicted_name]),
            "closest_reference_class_label": 0 if closest == "bonafide" else 1,
            "closest_reference_class_name": closest,
            "class_reference_agreement": bool(closest == predicted_name),
            "bonafide_class_distance": distances["bonafide"], "spoof_class_distance": distances["spoof"],
            "bonafide_normalized_distance": float(normalized["bonafide"]),
            "spoof_normalized_distance": float(normalized["spoof"])}
