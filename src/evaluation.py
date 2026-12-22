"""Selective classification metrics with explicit zero-denominator handling."""
import numpy as np


def selective_metrics(labels, predicted, accepted, policy):
    from .modeling import validate_labels
    labels, predicted, accepted = np.asarray(labels), np.asarray(predicted), np.asarray(accepted)
    if labels.ndim != 1 or labels.shape != predicted.shape or labels.shape != accepted.shape:
        raise ValueError("Expected matching one-dimensional labels, predictions and acceptance")
    if labels.size:
        labels, predicted = validate_labels(labels), validate_labels(predicted)
    if accepted.size and accepted.dtype != np.bool_:
        raise ValueError("Acceptance mask must be Boolean")
    accepted = accepted.astype(bool, copy=False)
    correct = labels == predicted
    total, count = labels.size, int(accepted.sum())
    good, bad = int(correct.sum()), int((~correct).sum())
    accepted_good, accepted_bad = int((accepted & correct).sum()), int((accepted & ~correct).sum())
    rejected_bad, rejected_good = bad - accepted_bad, good - accepted_good
    return dict(policy=policy, total_count=total, accepted_count=count, abstained_count=total-count,
                coverage=float(count/total) if total else 0.0, abstention_rate=float((total-count)/total) if total else 0.0, total_correct=good,
                total_incorrect=bad, accepted_correct=accepted_good, accepted_incorrect=accepted_bad,
                selective_accuracy=accepted_good/count if count else 0.0,
                selective_error_rate=accepted_bad/count if count else 0.0,
                incorrect_rejected=rejected_bad, correct_rejected=rejected_good,
                error_detection_rate=rejected_bad/bad if bad else 0.0,
                false_abstention_rate=rejected_good/good if good else 0.0)


POLICIES = ("classifier_only", "global_gate", "global_class_gate")
DECISION_COLUMNS = ("audio_file_name", "true_label", "predicted_label", "spoof_probability", "classifier_correct",
    "global_distance", "global_limit", "global_in_domain", "predicted_class_distance", "predicted_class_limit",
    "predicted_class_supported", "closest_reference_label", "class_reference_agreement",
    "classifier_only_accepted", "global_gate_accepted", "global_class_gate_accepted")


def load_test_data(bundle, path):
    from .modeling import read_feature_csv, validate_feature_frame
    data = read_feature_csv(path)
    X, y, names = validate_feature_frame(data, bundle["feature_names"])
    if "audio_file_name" not in data or data.audio_file_name.isna().any() or data.audio_file_name.duplicated().any():
        raise ValueError("Holdout requires unique audio_file_name identifiers")
    if "split" in data and set(data.split) != {"test"}:
        raise ValueError("Evaluation requires the test split")
    forbidden = set(bundle.get("training_recordings", [])) | set(bundle.get("validation_recordings", []))
    if forbidden & set(data.audio_file_name):
        raise ValueError("Holdout overlaps training or validation recordings")
    return data, X, y


def evaluate_reliability(bundle, test_csv):
    from .inference import validate_bundle, assess_feature_reliability
    import pandas as pd
    validate_bundle(bundle, require_reliability=True)
    data, X, y = load_test_data(bundle, test_csv)
    scores = np.asarray(bundle["model"].predict_proba(X), float)[:, 1]
    if scores.shape != y.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid classifier probabilities")
    predicted = (scores >= bundle["threshold"]).astype(int)
    rows = []
    for key, truth, label, score, values in zip(data.audio_file_name, y, predicted, scores, X):
        result = assess_feature_reliability(bundle, values, int(label))
        accepted = result["in_domain"] and result["predicted_class_supported"] and result["class_reference_agreement"]
        rows.append(dict(zip(DECISION_COLUMNS, [str(key), int(truth), int(label), float(score), bool(truth == label),
            result["global_distance"], result["global_distance_threshold"], result["in_domain"],
            result["predicted_class_distance"], result["predicted_class_distance_threshold"], result["predicted_class_supported"],
            result["closest_reference_class_label"], result["class_reference_agreement"], True, result["in_domain"], bool(accepted)])))
    decisions = pd.DataFrame(rows, columns=DECISION_COLUMNS)
    metrics = pd.DataFrame([selective_metrics(y, predicted, decisions[policy + "_accepted"].to_numpy(bool), policy) for policy in POLICIES])
    return metrics, decisions
