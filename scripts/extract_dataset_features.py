"""Extract balanced clean features from local ASVspoof LA, without network or audio copies."""
import argparse
from pathlib import Path
import pandas as pd
from src.dataset import local_paths, read_protocol, assert_disjoint
from src.preprocessing import load_audio_bytes
from src.feature_extraction import extract_recording_features, feature_names, FEATURE_VERSION
from src.modeling import validate_feature_frame
from src.artifacts import check_outputs, csv_bytes, write_artifacts


def extract_rows(records):
    rows, errors, counts = [], [], {0: 0, 1: 0}
    for record in records.to_dict("records"):
        try:
            signal, sample_rate = load_audio_bytes(Path(record["audio_path"]).read_bytes())
            values = extract_recording_features(signal, sample_rate)["features"]
            if list(values) != feature_names() or not all(type(v) is float for v in values.values()):
                raise ValueError("Invalid ordered feature result")
            rows.append({**record, "variant": "clean", "feature_version": FEATURE_VERSION,
                         "noise_snr_db": None, **values})
            counts[int(record["label"])] += 1
            if len(rows) % 10 == 0:
                print(f"Successful {len(rows)}: bonafide={counts[0]}, spoof={counts[1]}, failed={len(errors)}", flush=True)
        except (ValueError, OSError, RuntimeError) as exc:
            errors.append({"audio_file_name": record["audio_file_name"], "error": str(exc)})
            print(f"Failed {record['audio_file_name']}: {str(exc)[:180]}", flush=True)
    print(f"Success: bonafide={counts[0]}, spoof={counts[1]}; failed={len(errors)}", flush=True)
    if errors or len(rows) != len(records):
        raise ValueError(f"Extraction failed for {len(errors)} recordings; no CSV was written")
    result = pd.DataFrame(rows)
    validate_feature_frame(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", default="data/raw/asvspoof2019/LA")
    p.add_argument("--partition", "--split", choices=["train", "dev", "validation", "eval", "test"], default="train")
    p.add_argument("--per-class", type=int, required=True)
    p.add_argument("--attack-ids", nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude-csv", action="append", default=[])
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    protocol, audio, split = local_paths(a.dataset_root, a.partition)
    check_outputs([a.output], a.overwrite, [protocol, *a.exclude_csv])
    records = read_protocol(protocol, audio, split, a.per_class, a.seed, a.attack_ids)
    assert_disjoint(records, *[pd.read_csv(path) for path in a.exclude_csv])
    result = extract_rows(records)
    write_artifacts({a.output: csv_bytes(result)}, a.overwrite, [protocol, *a.exclude_csv])
    print(f"Wrote {len(result)} validated rows to {a.output}")


if __name__ == "__main__":
    main()
