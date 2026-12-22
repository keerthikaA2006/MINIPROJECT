import numpy as np
import pandas as pd
from PIL import Image
import pytest

from scripts import compare_mixed_domain_models as comparison
from src.feature_extraction import feature_names
from src.modeling import evaluate_binary


def test_mixed_domain_comparison(tmp_path, monkeypatch):
    production = {p: p.read_bytes() for p in (comparison.ROOT / "models").glob("*.joblib")}
    assert {"best_model.joblib", "reliability_model_v2.joblib"} <= {p.name for p in production}
    train, validation = map(pd.read_csv, (comparison.TRAIN_CSV, comparison.VALIDATION_CSV))
    names = feature_names()
    reads, fits, predictions = [], [], []
    read_csv = comparison.read_feature_csv

    def read_development_csv(path):
        assert path in (comparison.TRAIN_CSV, comparison.VALIDATION_CSV)
        reads.append(path)
        return read_csv(path)

    def observe(fit):
        def observed_fit(X, y):
            np.testing.assert_array_equal(X, train[names].to_numpy())
            np.testing.assert_array_equal(y, train.label.to_numpy())
            fits.append(fit)
            model = fit(X, y)
            predict = model.predict_proba

            def observed_predict(V):
                np.testing.assert_array_equal(V, validation[names].to_numpy())
                predictions.append(fit)
                return predict(V)

            model.predict_proba = observed_predict
            return model
        return observed_fit

    boosting = comparison.GradientBoostingClassifier

    def observed_boosting(**kwargs):
        model = boosting(**kwargs)
        model.fit = observe(model.fit)
        return model

    monkeypatch.setattr(comparison, "read_feature_csv", read_development_csv)
    for name in ("train_logistic_regression", "train_random_forest", "train_svm"):
        monkeypatch.setattr(comparison, name, observe(getattr(comparison, name)))
    monkeypatch.setattr(comparison, "GradientBoostingClassifier", observed_boosting)

    metrics, paths = comparison.write_comparison(tmp_path)
    repeated, repeated_rows = comparison.compare_models(comparison.TRAIN_CSV, comparison.VALIDATION_CSV)
    assert reads == [comparison.TRAIN_CSV, comparison.VALIDATION_CSV] * 2
    assert len(fits) == 8 and fits == predictions
    timing = ["training_seconds", "prediction_seconds"]
    pd.testing.assert_frame_equal(metrics.drop(columns=timing), repeated.drop(columns=timing), check_exact=True)
    assert np.isfinite(metrics[timing]).all().all() and (metrics[timing] >= 0).all().all()

    assert len(paths) == 5
    saved, rows = [pd.read_csv(path, float_precision="round_trip") for path in paths[:2]]
    assert list(saved) == ("model threshold accuracy precision recall f1 roc_auc eer tn fp fn tp "
                           "training_seconds prediction_seconds training_row_count validation_row_count random_seed").split()
    assert list(rows) == ("model validation_row_index audio_file_name variant true_label "
                          "spoof_probability threshold predicted_label").split()
    pd.testing.assert_frame_equal(saved, metrics, check_exact=True)
    pd.testing.assert_frame_equal(rows, repeated_rows, check_exact=True)
    assert saved.model.tolist() == [
        "logistic_regression", "random_forest", "support_vector_machine", "gradient_boosting",
    ]
    scores = saved[["threshold", *comparison.METRICS]].to_numpy()
    assert np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
    assert saved.training_row_count.eq(len(train)).all()
    assert saved.validation_row_count.eq(len(validation)).all()
    assert saved.random_seed.eq(42).all()
    for record in saved.itertuples(index=False):
        group = rows[rows.model == record.model]
        np.testing.assert_array_equal(group.validation_row_index, validation.index)
        for field in ("audio_file_name", "variant"):
            np.testing.assert_array_equal(group[field], validation[field])
        np.testing.assert_array_equal(group.true_label, validation.label)
        assert group.threshold.eq(record.threshold).all()
        assert record.threshold == comparison.select_threshold(group.true_label, group.spoof_probability)
        np.testing.assert_array_equal(group.predicted_label, group.spoof_probability >= record.threshold)
        assert sum(getattr(record, field) for field in comparison.COUNTS) == len(validation)
        for field, value in evaluate_binary(group.true_label, group.spoof_probability, record.threshold).items():
            assert getattr(record, field) == value

    for path in paths[2:]:
        with Image.open(path) as figure:
            assert figure.format == "PNG"
            assert all(round(dpi, 2) >= 300 for dpi in figure.info["dpi"])
            assert figure.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
            figure.load()
    assert {p: p.read_bytes() for p in production} == production


@pytest.mark.parametrize("slot", [0, 1])
def test_rejects_test_split(paired_csvs, slot):
    inputs = [paired_csvs["train"], paired_csvs["validation"]]
    # Ensure the non-holdout input passes mixed-domain metadata checks.
    train = pd.read_csv(inputs[0])
    train.loc[0, "variant"] = "20db"
    train.to_csv(inputs[0], index=False)
    inputs[slot] = paired_csvs["test"]
    with pytest.raises(ValueError, match="Expected only"):
        comparison.compare_models(*inputs)
