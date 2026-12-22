"""Local ASVspoof protocol loading and split provenance checks."""
from pathlib import Path
import pandas as pd


def read_protocol(protocol, audio_dir, split, per_class=None, seed=42, attack_ids=None):
    rows = []
    for line in Path(protocol).read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[4] not in {"bonafide", "spoof"}:
            raise ValueError("Expected five-column ASVspoof LA protocol with ground-truth labels")
        speaker, key, _, system, label = fields
        if not key or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in key):
            raise ValueError("Invalid recording identifier")
        path = Path(audio_dir).resolve() / (key + ".flac")
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append(dict(speaker_id=speaker, audio_file_name=key, audio_path=str(path),
                         system_id=system, label=int(label == "spoof"), label_name=label, split=split))
    data = pd.DataFrame(rows)
    if data.empty or set(data.label) != {0, 1} or data.audio_file_name.duplicated().any():
        raise ValueError("Protocol must contain unique recordings and both classes")
    if attack_ids:
        requested = set(attack_ids)
        known = set(data.loc[data.label == 1, "system_id"])
        if not requested <= known:
            raise ValueError("Requested attack IDs are absent from the protocol")
        data = data[(data.label == 0) | data.system_id.isin(requested)].copy()
    return balanced_selection(data, per_class, seed)


def balanced_selection(data, per_class=None, seed=42):
    from .validation import integer
    seed = integer(seed, "Seed", 0)
    if per_class is None:
        return data.copy().reset_index(drop=True)
    per_class = integer(per_class, "Per-class count")
    if set(data.label) != {0, 1} or data.groupby("label").size().min() < per_class:
        raise ValueError("Insufficient recordings for requested per-class count")
    selected = []
    for label in (0, 1):
        groups = [g.sample(frac=1, random_state=seed).to_dict("records")
                  for _, g in data[data.label == label].groupby("system_id", sort=True)]
        count = 0
        while count < per_class:
            for group in groups:
                if group and count < per_class:
                    selected.append(group.pop())
                    count += 1
    return pd.DataFrame(selected).reset_index(drop=True)


def local_paths(dataset_root, partition):
    partitions = {"train": ("train", "trn", "train"), "dev": ("dev", "trl", "validation"),
                  "validation": ("dev", "trl", "validation"), "eval": ("eval", "trl", "test"),
                  "test": ("eval", "trl", "test")}
    if partition not in partitions:
        raise ValueError("Unknown partition")
    native, suffix, split = partitions[partition]
    root = Path(dataset_root).resolve()
    if not (root / "ASVspoof2019_LA_cm_protocols").is_dir() and (root / "LA").is_dir():
        root = root / "LA"
    protocol = root / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{native}.{suffix}.txt"
    audio = root / f"ASVspoof2019_LA_{native}" / "flac"
    if not protocol.is_file() or not audio.is_dir():
        raise FileNotFoundError(f"Missing local LA protocol/audio: {protocol}, {audio}")
    return protocol, audio, split


def assert_disjoint(*frames):
    seen = set()
    for frame in frames:
        if "audio_file_name" not in frame:
            raise ValueError("Missing audio_file_name provenance")
        keys = set(frame.audio_file_name.astype(str))
        if seen & keys:
            raise ValueError("Recording overlap between splits: " + str(sorted(seen & keys)[:5]))
        seen.update(keys)
