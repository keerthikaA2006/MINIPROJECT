"""Inspect a representative local recording without copying or altering audio."""
import argparse
import json
from pathlib import Path
import numpy as np
from src.dataset import local_paths
from src.preprocessing import decode_audio


def check_audio(path):
    signal, metadata = decode_audio(Path(path).read_bytes())
    return {"path": str(Path(path).resolve()), **metadata, "mono_rms": float(np.sqrt(np.mean(signal**2))),
            "mono_min": float(signal.min()), "mono_max": float(signal.max())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", default="data/raw/asvspoof2019/LA")
    p.add_argument("--partition", choices=["train", "dev", "eval"], default="train")
    p.add_argument("--audio-path")
    a = p.parse_args()
    if a.audio_path:
        path = Path(a.audio_path)
    else:
        _, audio, _ = local_paths(a.dataset_root, a.partition)
        path = min(audio.glob("*.flac"))
    print(json.dumps(check_audio(path), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
