from __future__ import annotations
import numpy as np
from .feature_extraction import extract_recording_features, feature_names, FEATURE_VERSION
from .perturbations import perturbations, PERTURBATION_VERSION
from .reliability import domain_distance, assess_class_conditional_domain_reliability


UNCERTAINTY_EXPLANATIONS = {
    "outside_training_domain": "The recording is outside the calibrated training feature distribution.",
    "unstable_under_perturbation": "The classifier changed excessively under controlled perturbation.",
    "outside_predicted_class_domain": "The recording is outside the calibrated feature distribution of the predicted class.",
    "class_reference_disagreement": "The closest class-specific feature reference disagrees with the classifier.",
}


def validate_bundle(bundle, require_reliability=False):
    from .validation import scalar
    from .reliability import validate_reference, CLASS_KEYS
    if not isinstance(bundle, dict) or not {"model", "feature_names", "threshold", "model_name"} <= bundle.keys():
        raise ValueError("Malformed classifier bundle")
    if bundle.get("feature_version", FEATURE_VERSION) != FEATURE_VERSION or bundle["feature_names"] != feature_names():
        raise ValueError("Incompatible feature version/schema; regenerate features and retrain")
    if list(getattr(bundle["model"], "classes_", [])) != [0, 1] or not callable(getattr(bundle["model"], "predict_proba", None)):
        raise ValueError("Fitted model classes must be [0, 1]")
    scalar(bundle["threshold"], "Decision threshold", 0, 1)
    if require_reliability:
        r = bundle.get("reliability", {})
        if not isinstance(r, dict) or r.get("version") != 2:
            raise ValueError("Reliability bundle version 2 required; recalibrate the model")
        required = {"domain_reference", "domain_threshold", "domain_quantile", "stability_threshold", "stability_quantile",
                    "class_domain_references", "class_domain_thresholds", "class_domain_quantile"}
        if not required <= r.keys():
            raise ValueError("Malformed v2 reliability metadata; recalibrate the model")
        validate_reference(r["domain_reference"], bundle["feature_names"])
        for key in ("class_domain_references", "class_domain_thresholds"):
            if not isinstance(r[key], dict) or set(r[key]) != CLASS_KEYS:
                raise ValueError("Malformed v2 class dictionaries; expected bonafide and spoof")
        for name in ("bonafide", "spoof"):
            validate_reference(r["class_domain_references"][name], bundle["feature_names"])
            scalar(r["class_domain_thresholds"][name], "Class threshold", 0, strict_min=True)
        scalar(r["domain_threshold"], "Domain threshold", 0, strict_min=True)
        scalar(r["stability_threshold"], "Stability threshold", 0, 1, strict_min=True)
        for key in ("domain_quantile", "stability_quantile", "class_domain_quantile"):
            if scalar(r[key], key, 0, 1, strict_min=True) == 1:
                raise ValueError("Calibration quantiles must be strictly below 1")


def predict_features(bundle, feature_values):
    validate_bundle(bundle)
    vector = np.array([[feature_values[name] for name in bundle["feature_names"]]], float)
    if not np.isfinite(vector).all():
        raise ValueError("Features must be finite")
    probabilities = np.asarray(bundle["model"].predict_proba(vector), float)
    if probabilities.shape != (1, 2) or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)) or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Classifier returned invalid probabilities")
    probability = float(probabilities[0, 1])
    threshold = float(bundle["threshold"])
    label = int(probability >= threshold)
    return {"spoof_probability": probability, "bonafide_probability": 1 - probability,
            "decision_threshold": threshold, "predicted_label": label,
            "classifier_decision": "Likely Spoof" if label else "Likely Bonafide",
            "feature_vector": vector[0]}


def explain_features(bundle, values):
    """Exact additive logit contributions for the standardized logistic pipeline."""
    model = bundle["model"]
    if not hasattr(model, "named_steps") or "scale" not in model.named_steps:
        return None
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        return None
    standardized = model.named_steps["scale"].transform(np.asarray(values).reshape(1, -1))[0]
    contributions = standardized * classifier.coef_[0]
    intercept = float(classifier.intercept_[0])
    logit = float(intercept + contributions.sum())
    if not np.isclose(logit, float(model.decision_function(np.asarray(values).reshape(1, -1))[0]), atol=1e-10, rtol=1e-10):
        raise ValueError("Contributions do not reconstruct the classifier decision function")
    evidence = dict(zip(bundle["feature_names"], map(float, contributions)))
    return {"intercept": intercept, "logit": logit, "contributions": evidence,
            "toward_spoof": sorted([(n, v) for n, v in evidence.items() if v > 0], key=lambda item: (-item[1], item[0])),
            "toward_bonafide": sorted([(n, v) for n, v in evidence.items() if v < 0], key=lambda item: (item[1], item[0]))}


def measure_stability(signal, sample_rate, bundle, base_probability=None):
    if base_probability is None:
        base_probability = predict_features(bundle, extract_recording_features(signal, sample_rate)["features"])["spoof_probability"]
    scores = {}
    try:
        variants = perturbations(signal, sample_rate)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"Could not generate controlled perturbations: {exc}") from exc
    from .perturbations import PERTURBATION_NAMES
    from .validation import scalar
    base_probability = scalar(base_probability, "Original probability", 0, 1)
    if tuple(variants) != PERTURBATION_NAMES:
        raise ValueError("Unexpected controlled perturbation ordering")
    for name, x in variants.items():
        try:
            scores[name] = predict_features(bundle, extract_recording_features(x, sample_rate)["features"])["spoof_probability"]
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"Perturbation {name} failed: {exc}") from exc
    return float(max(abs(score - base_probability) for score in scores.values())), scores


def assess_feature_reliability(bundle, values, label):
    r = bundle["reliability"]
    distance = domain_distance(values, r["domain_reference"])
    result = assess_class_conditional_domain_reliability(values, label,
                r["class_domain_references"], r["class_domain_thresholds"])
    result.update(global_distance=distance, global_distance_threshold=r["domain_threshold"],
                  in_domain=bool(distance <= r["domain_threshold"]))
    return result


def predict_recording(signal, sample_rate, bundle):
    extracted = extract_recording_features(signal, sample_rate)
    result = predict_features(bundle, extracted["features"])
    result.update(extracted)
    result["explanation"] = explain_features(bundle, result["feature_vector"])
    return result


def predict_recording_with_reliability(signal, sample_rate, bundle):
    validate_bundle(bundle, require_reliability=True)
    result = predict_recording(signal, sample_rate, bundle)
    result.update(assess_feature_reliability(bundle, result["feature_vector"], result["predicted_label"]))
    variation, scores = measure_stability(signal, sample_rate, bundle, result["spoof_probability"])
    limit = float(bundle["reliability"]["stability_threshold"])
    checks = {"outside_training_domain": result["in_domain"],
              "unstable_under_perturbation": variation <= limit,
              "outside_predicted_class_domain": result["predicted_class_supported"],
              "class_reference_disagreement": result["class_reference_agreement"]}
    result.update(predicted_class_label=result["predicted_label"],
                  predicted_class_name="spoof" if result["predicted_label"] else "bonafide",
                  maximum_probability_variation=variation, perturbation_probabilities=scores,
                  stability_threshold=limit, stable=bool(variation <= limit),
                  uncertainty_reasons=[name for name, passed in checks.items() if not passed],
                  final_decision=result["classifier_decision"] if all(checks.values()) else "Uncertain")
    return result


def score_segments(signal, sample_rate, bundle, segment_seconds=1.5, hop_seconds=.75):
    from .validation import finite_array, integer, scalar
    x = finite_array(signal, 1, "Signal")
    sample_rate = integer(sample_rate, "Sample rate")
    segment_seconds = scalar(segment_seconds, "Segment duration", 0, strict_min=True)
    hop_seconds = scalar(hop_seconds, "Segment hop", 0, strict_min=True)
    if sample_rate <= 0 or segment_seconds <= 0 or hop_seconds <= 0 or hop_seconds > segment_seconds or x.ndim != 1 or not x.size:
        raise ValueError("Invalid segment parameters")
    length, hop = max(1, round(segment_seconds * sample_rate)), max(1, round(hop_seconds * sample_rate))
    last = max(0, x.size - length)
    starts = sorted(set([*range(0, last + 1, hop), last]))
    rows = []
    for start in starts:
        end = min(x.size, start + length)
        result = predict_features(bundle, extract_recording_features(x[start:end], sample_rate)["features"])
        rows.append({"start_seconds": start / sample_rate, "end_seconds": end / sample_rate,
                     "midpoint_seconds": (start + end) / (2 * sample_rate),
                     "spoof_probability": result["spoof_probability"]})
    return rows
