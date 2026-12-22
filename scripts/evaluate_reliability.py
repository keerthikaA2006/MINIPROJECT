"""Feature-only selective evaluation: exactly three policies, no waveform perturbations."""
import argparse
import joblib
from src.evaluation import evaluate_reliability
from src.artifacts import check_outputs, write_artifacts, csv_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/reliability_model_v2.joblib")
    p.add_argument("--test-csv", default="data/features/final_test_v2_features.csv")
    p.add_argument("--metrics-output", default="reports/reliability_metrics.csv")
    p.add_argument("--decisions-output", default="reports/reliability_decisions.csv")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    inputs = [a.model, a.test_csv]
    check_outputs([a.metrics_output, a.decisions_output], a.overwrite, inputs)
    bundle = joblib.load(a.model)
    before = joblib.hash(bundle)
    metrics, decisions = evaluate_reliability(bundle, a.test_csv)
    if joblib.hash(bundle) != before:
        raise RuntimeError("Evaluation changed the model bundle")
    write_artifacts({a.metrics_output: csv_bytes(metrics), a.decisions_output: csv_bytes(decisions)}, a.overwrite, inputs)
    print("Perturbation stability is not evaluated from feature CSVs.")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
