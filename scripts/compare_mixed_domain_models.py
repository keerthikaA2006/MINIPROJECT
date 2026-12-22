"""Compare classifiers on the existing mixed-domain development splits."""
import argparse
from io import BytesIO
from pathlib import Path
from time import perf_counter

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from scripts.train_baselines import select_threshold
from src.artifacts import csv_bytes, write_artifacts
from src.dataset import assert_disjoint
from src.modeling import (
    RANDOM_SEED, evaluate_binary, read_feature_csv, train_logistic_regression, train_random_forest,
    validate_feature_frame, validate_training_arrays,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data/features/train_features.csv"
VALIDATION_CSV = ROOT / "data/features/validation_features.csv"
STEM = "mixed_domain_model"
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "eer")
COUNTS = ("tn", "fp", "fn", "tp")
COLUMNS = ("model", "threshold", *METRICS, *COUNTS, "training_seconds",
           "prediction_seconds", "training_row_count", "validation_row_count", "random_seed")
LABELS = ("Logistic regression", "Random forest", "Support vector machine", "Gradient boosting")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


def train_svm(X, y):
    return make_pipeline(StandardScaler(), SVC(
        probability=True, class_weight="balanced", random_state=RANDOM_SEED,
    )).fit(X, y)


def compare_models(train_csv, validation_csv):
    train, validation = read_feature_csv(train_csv), read_feature_csv(validation_csv)
    for frame, split in ((train, "train"), (validation, "validation")):
        if "split" not in frame or set(frame.split) != {split}:
            raise ValueError(f"Expected only {split} rows")
        if "audio_file_name" not in frame or frame.audio_file_name.isna().any():
            raise ValueError(f"Missing recording identifiers in {split}")
        if "variant" not in frame or set(frame.variant) != {"clean", "20db"}:
            raise ValueError(f"Expected clean and 20-dB rows in {split}")
    assert_disjoint(train, validation)
    X, y, names = validate_feature_frame(train)
    V, vy, _ = validate_feature_frame(validation, names)
    X, y = validate_training_arrays(X, y)
    if set(vy) != {0, 1}:
        raise ValueError("Both classes are required in validation")

    trainers = (
        ("logistic_regression", train_logistic_regression),
        ("random_forest", train_random_forest),
        ("support_vector_machine", train_svm),
        ("gradient_boosting", GradientBoostingClassifier(random_state=RANDOM_SEED).fit),
    )
    comparison, predictions = [], []
    for name, fit in trainers:
        started = perf_counter()
        model = fit(X, y)
        training_seconds = perf_counter() - started
        spoof_column = list(model.classes_).index(1)
        started = perf_counter()
        scores = model.predict_proba(V)[:, spoof_column]
        prediction_seconds = perf_counter() - started
        threshold = select_threshold(vy, scores)
        comparison.append(dict(
            model=name, threshold=threshold, **evaluate_binary(vy, scores, threshold),
            training_seconds=training_seconds, prediction_seconds=prediction_seconds,
            training_row_count=len(y), validation_row_count=len(vy), random_seed=RANDOM_SEED,
        ))
        predictions.append(pd.DataFrame(dict(
            model=name, validation_row_index=validation.index, audio_file_name=validation.audio_file_name,
            variant=validation.variant, true_label=vy, spoof_probability=scores,
            threshold=threshold, predicted_label=(scores >= threshold).astype(int),
        )))
    return pd.DataFrame(comparison, columns=COLUMNS), pd.concat(predictions, ignore_index=True)


def png_bytes(figure):
    buffer = BytesIO()
    FigureCanvasAgg(figure).print_figure(buffer, format="png", dpi=300, facecolor="white")
    return buffer.getvalue()


def make_figures(comparison):
    metrics = Figure(figsize=(10, 5), layout="constrained")
    ax = metrics.subplots()
    positions = np.arange(len(METRICS))
    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        ax.bar(positions + (i - 1.5) * .19, comparison.iloc[i][list(METRICS)].astype(float),
               width=.18, label=label, color=color)
    ax.set_xticks(positions, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "EER"])
    ax.set(ylabel="Metric value", ylim=(0, 1.05))
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.13), ncols=2, frameon=False)

    thresholds = Figure(figsize=(8, 3.5), layout="constrained")
    ax = thresholds.subplots()
    bars = ax.barh(LABELS, comparison.threshold, color=COLORS)
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.invert_yaxis()
    ax.set(xlabel="Validation decision threshold", xlim=(0, 1.12), xticks=np.linspace(0, 1, 6))
    ax.grid(axis="x", alpha=.25)
    ax.set_axisbelow(True)

    matrices = Figure(figsize=(8, 6.8), layout="constrained")
    axes = matrices.subplots(2, 2)
    vmax = comparison[list(COUNTS)].to_numpy().max()
    for ax, label, counts in zip(axes.flat, LABELS, comparison[list(COUNTS)].to_numpy()):
        matrix = counts.reshape(2, 2)
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for (row, col), count in np.ndenumerate(matrix):
            ax.text(col, row, str(count), ha="center", va="center",
                    color="white" if count > vmax * .6 else "#202020", fontsize=12)
        ax.set_xticks([0, 1], ["Bonafide", "Spoof"])
        ax.set_yticks([0, 1], ["Bonafide", "Spoof"])
        ax.set(title=label, xlabel="Predicted label", ylabel="True label")
    matrices.colorbar(image, ax=axes, label="Validation rows", shrink=.8)
    return {
        f"figures/{STEM}_metrics.png": png_bytes(metrics),
        f"figures/{STEM}_thresholds.png": png_bytes(thresholds),
        "figures/mixed_domain_confusion_matrices.png": png_bytes(matrices),
    }


def write_comparison(report_dir, overwrite=False):
    comparison, predictions = compare_models(TRAIN_CSV, VALIDATION_CSV)
    comparison_csv = csv_bytes(comparison)
    figure_data = pd.read_csv(BytesIO(comparison_csv), float_precision="round_trip")
    outputs = {
        report_dir / f"{STEM}_comparison.csv": comparison_csv,
        report_dir / f"{STEM}_predictions.csv": csv_bytes(predictions),
    }
    outputs.update({report_dir / name: content for name, content in make_figures(figure_data).items()})
    protected = [TRAIN_CSV, VALIDATION_CSV, *(ROOT / "models").glob("*.joblib")]
    write_artifacts(outputs, overwrite, protected)
    return comparison, tuple(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    comparison, paths = write_comparison(ROOT / "reports", args.overwrite)
    print(comparison.to_csv(index=False), end="")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
