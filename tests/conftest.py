import os
from pathlib import Path
import uuid
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
TEST_ROOT = Path(__file__).resolve().parents[1] / ".test_runs"
TEST_ROOT.mkdir(exist_ok=True)
for name in ("TMP", "TEMP", "TMPDIR"):
    os.environ[name] = str(TEST_ROOT)
import tempfile
tempfile.tempdir = str(TEST_ROOT)


def pytest_configure(config):
    if not config.option.basetemp:
        config.option.basetemp = str(TEST_ROOT / ("pytest-" + uuid.uuid4().hex))


import pytest

@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    import socket
    def forbidden(*args, **kwargs):
        raise AssertionError("Automated tests must not access the network")
    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def numeric_tables():
    import numpy as np
    import pandas as pd
    from src.feature_extraction import feature_names, FEATURE_VERSION
    rng = np.random.default_rng(123)
    def table(split, count=20):
        y = np.tile([0, 1], count // 2)
        X = rng.normal(size=(count, 39)) * .6 + (y[:, None] * 2 - 1)
        data = pd.DataFrame(X, columns=feature_names())
        data["label"] = y
        data["audio_file_name"] = [f"{split}_{i}" for i in range(count)]
        data["speaker_id"] = [f"{split}_speaker_{i % 4}" for i in range(count)]
        data["system_id"] = ["A01" if v else "-" for v in y]
        data["split"] = split
        data["variant"] = "clean"
        data["noise_snr_db"] = float("nan")
        data["feature_version"] = FEATURE_VERSION
        # Writers use canonical ordered feature columns after metadata.
        return data[[n for n in data if n not in feature_names()] + feature_names()]
    return {split: table(split) for split in ("train", "validation", "test")}


@pytest.fixture
def classifier_bundle(numeric_tables):
    from src.modeling import validate_feature_frame, train_logistic_regression
    from src.feature_extraction import FEATURE_VERSION
    X, y, names = validate_feature_frame(numeric_tables["train"])
    return {"model": train_logistic_regression(X, y), "model_name": "logistic_regression", "threshold": .5,
            "feature_names": names, "feature_version": FEATURE_VERSION,
            "training_recordings": list(numeric_tables["train"].audio_file_name),
            "validation_recordings": list(numeric_tables["validation"].audio_file_name)}


@pytest.fixture
def reliable_bundle(classifier_bundle, numeric_tables):
    from src.modeling import validate_feature_frame
    from src.reliability import fit_domain_reference, fit_class_conditional_domain_references
    X, y, names = validate_feature_frame(numeric_tables["train"])
    result = dict(classifier_bundle)
    result["reliability"] = {"version": 2, "domain_reference": fit_domain_reference(X, names),
        "domain_threshold": 30.0, "domain_quantile": .95, "stability_threshold": .5, "stability_quantile": .95,
        "class_domain_references": fit_class_conditional_domain_references(X, y, names),
        "class_domain_thresholds": {"bonafide": 30.0, "spoof": 30.0}, "class_domain_quantile": .95}
    return result


@pytest.fixture
def paired_csvs(tmp_path, numeric_tables):
    import numpy as np
    from src.feature_extraction import feature_names
    clean = numeric_tables["validation"]
    noisy = clean.iloc[:10].copy()
    noisy[feature_names()] += np.random.default_rng(11).normal(0, .2, (len(noisy), 39))
    noisy["variant"], noisy["noise_snr_db"] = "20db", 20.0
    from scripts.combine_feature_sets import combine_feature_sets
    combined = combine_feature_sets([clean, noisy])
    paths = {}
    for key, frame in (("train", numeric_tables["train"]), ("validation", combined), ("clean", clean), ("noisy", noisy), ("test", numeric_tables["test"])):
        path = tmp_path / (key + ".csv")
        frame.to_csv(path, index=False)
        paths[key] = path
    return paths


@pytest.fixture
def local_dataset(tmp_path):
    import numpy as np
    import soundfile as sf
    root = tmp_path / "LA"
    protocols = root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    for partition, suffix in (("train", "trn"), ("dev", "trl"), ("eval", "trl")):
        audio = root / f"ASVspoof2019_LA_{partition}" / "flac"
        audio.mkdir(parents=True)
        rows = []
        for i in range(8):
            key, label = f"LA_{partition}_{i}", i % 2
            attack = (f"A{7 + (i//2)%2:02}" if partition == "eval" else f"A{1 + (i//2)%2:02}") if label else "-"
            t = np.arange(1200) / 16000
            x = .15 * np.sin(2 * np.pi * (220 + i * 30) * t) + np.random.default_rng(i).normal(0, .005 + label * .02, t.size)
            sf.write(audio / (key + ".flac"), x, 16000)
            rows.append(f"{partition}_speaker_{i} {key} - {attack} {'spoof' if label else 'bonafide'}")
        (protocols / f"ASVspoof2019.LA.cm.{partition}.{suffix}.txt").write_text("\n".join(rows))
    return root


@pytest.fixture
def run_cli(monkeypatch):
    import importlib
    import sys
    def run(module, *args):
        monkeypatch.setattr(sys, "argv", [module, *map(str, args)])
        return importlib.import_module(module).main()
    return run
