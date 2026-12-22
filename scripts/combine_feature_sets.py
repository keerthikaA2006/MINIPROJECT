"""Validate clean/noisy composite identities and publish one ordered feature CSV."""
import argparse
import pandas as pd
from src.feature_extraction import feature_names
from src.modeling import read_feature_csv, validate_feature_frame, META
from src.artifacts import check_outputs, write_artifacts, csv_bytes


def combine_feature_sets(frames):
    if not frames:
        raise ValueError("At least one feature table is required")
    for frame in frames:
        validate_feature_frame(frame)
        if [name for name in frame.columns if name not in META] != feature_names():
            raise ValueError("Ordered feature schemas must match exactly")
        if not {"audio_file_name", "variant", "split", "speaker_id", "system_id"} <= set(frame):
            raise ValueError("Missing identity metadata")
    result = pd.concat(frames, ignore_index=True, sort=False)
    if result[["audio_file_name", "variant"]].isna().any().any() or result.duplicated(["audio_file_name", "variant"]).any():
        raise ValueError("Duplicate or missing recording/variant identifiers")
    if result.split.nunique() != 1:
        raise ValueError("Cannot combine different dataset splits")
    for _, group in result.groupby("audio_file_name", sort=False):
        for field in ("label", "split", "speaker_id", "system_id", "audio_path"):
            if field in group and group[field].nunique(dropna=False) != 1:
                raise ValueError(f"Conflicting {field} for matched recording")
    result = result[[name for name in result if name in META] + feature_names()].copy()
    validate_feature_frame(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    check_outputs([a.output], a.overwrite, a.inputs)
    result = combine_feature_sets([read_feature_csv(path) for path in a.inputs])
    write_artifacts({a.output: csv_bytes(result)}, a.overwrite, a.inputs)
    print(f"Wrote {len(result)} combined rows to {a.output}")


if __name__ == "__main__":
    main()
