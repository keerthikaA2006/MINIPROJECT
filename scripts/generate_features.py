"""Generate versioned features from locally licensed ASVspoof LA audio."""
import argparse
from pathlib import Path
import pandas as pd
from src.dataset import read_protocol, assert_disjoint
from src.preprocessing import load_audio_bytes
from src.feature_extraction import extract_recording_features, FEATURE_VERSION
from src.perturbations import add_noise, recording_seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", required=True)
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--split", choices=["train", "validation", "test"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--per-class", type=int)
    p.add_argument("--augment-per-class", type=int, default=0)
    p.add_argument("--exclude-csv", action="append", default=[])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    output = Path(a.output)
    if output.exists() and not a.overwrite:
        raise FileExistsError(output)
    data = read_protocol(a.protocol, a.audio_dir, a.split, a.per_class, a.seed)
    assert_disjoint(data, *[pd.read_csv(path) for path in a.exclude_csv])
    if a.augment_per_class < 0 or a.augment_per_class > data.groupby("label").size().min():
        raise ValueError("Invalid augmentation count")
    if a.split == "test" and a.augment_per_class:
        raise ValueError("Keep the final holdout clean; use a separate robustness evaluation")
    augmented = set()
    if a.augment_per_class:
        for label in (0, 1):
            augmented.update(data[data.label == label].sample(n=a.augment_per_class,
                             random_state=a.seed).audio_file_name)
    rows = []
    for index, row in enumerate(data.to_dict("records")):
        x, sr = load_audio_bytes(Path(row["audio_path"]).read_bytes())
        variants = [("clean", x)]
        if row["audio_file_name"] in augmented:
            variants.append(("20db", add_noise(x, 20, recording_seed(row["audio_file_name"], a.seed))))
        for variant, signal in variants:
            features = extract_recording_features(signal, sr)["features"]
            rows.append({**row, "variant": variant, "feature_version": FEATURE_VERSION,
                         "noise_snr_db": 20 if variant == "20db" else None,
                         "noise_seed": recording_seed(row["audio_file_name"], a.seed) if variant == "20db" else None, **features})
        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(data)}", flush=True)
    from src.modeling import validate_feature_frame
    from src.artifacts import write_artifacts, csv_bytes
    frame = pd.DataFrame(rows)
    validate_feature_frame(frame)
    write_artifacts({output: csv_bytes(frame)}, a.overwrite, [a.protocol, *a.exclude_csv])
    print(f"Wrote {len(rows)} feature rows to {output}")


if __name__ == "__main__":
    main()
