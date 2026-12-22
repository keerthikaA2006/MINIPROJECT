"""Generate identity-matched deterministic noisy features from clean local CSV records."""
import argparse
from pathlib import Path
import pandas as pd
from src.modeling import read_feature_csv, validate_feature_frame
from src.dataset import balanced_selection
from src.preprocessing import load_audio_bytes
from src.perturbations import add_noise, recording_seed
from src.feature_extraction import extract_recording_features, feature_names
from src.validation import scalar
from src.artifacts import check_outputs, write_artifacts, csv_bytes


def generate_noise_features(clean, snr_db=20, seed=42, per_class=None):
    validate_feature_frame(clean)
    snr_db = scalar(snr_db, "SNR")
    required = {"variant", "audio_path", "audio_file_name", "split", "system_id", "speaker_id"}
    if not required <= set(clean) or set(clean.variant) != {"clean"} or clean.audio_file_name.duplicated().any():
        raise ValueError("Noise generation requires unique clean recordings and source metadata")
    selected = balanced_selection(clean, per_class, seed)
    rows = []
    for record in selected.to_dict("records"):
        signal, rate = load_audio_bytes(Path(record["audio_path"]).read_bytes())
        noise_seed = recording_seed(record["audio_file_name"], seed)
        noisy = add_noise(signal, snr_db, noise_seed)
        values = extract_recording_features(noisy, rate)["features"]
        metadata = {key: value for key, value in record.items() if key not in feature_names()}
        metadata.update(variant=f"{snr_db:g}db", noise_snr_db=snr_db, noise_seed=noise_seed)
        rows.append({**metadata, **values})
        if len(rows) % 10 == 0:
            print(f"Generated {len(rows)}/{len(selected)} matched noisy recordings", flush=True)
    result = pd.DataFrame(rows)
    validate_feature_frame(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean-csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--snr-db", type=float, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-class", type=int)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    check_outputs([a.output], a.overwrite, [a.clean_csv])
    data = generate_noise_features(read_feature_csv(a.clean_csv), a.snr_db, a.seed, a.per_class)
    data["source_csv"] = str(Path(a.clean_csv).resolve())
    write_artifacts({a.output: csv_bytes(data)}, a.overwrite, [a.clean_csv])
    print(f"Wrote {len(data)} matched noisy feature rows to {a.output}")


if __name__ == "__main__":
    main()
