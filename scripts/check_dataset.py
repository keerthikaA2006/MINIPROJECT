"""Read-only audit of local ASVspoof 2019 Logical Access audio and protocols."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import soundfile as sf
from src.dataset import local_paths
from src.artifacts import write_artifacts


def audit_dataset(dataset_root, all_headers=False):
    root = Path(dataset_root).resolve()
    if (root / "LA").is_dir():
        root = root / "LA"
    report = {"dataset_root": str(root), "dataset": "ASVspoof 2019 Logical Access",
              "partitions": {}, "free_bytes": shutil.disk_usage(root).free}
    digest = hashlib.sha256()
    total_bytes = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            stat = path.stat()
            total_bytes += stat.st_size
            digest.update(f"{path.relative_to(root).as_posix()}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    report.update(extracted_bytes=total_bytes, file_metadata_sha256=digest.hexdigest())
    archive = root.parent / "LA.zip"
    report.update(archive_path=str(archive), archive_bytes=archive.stat().st_size if archive.exists() else 0,
                  state="extracted_and_archive" if archive.exists() else "extracted")
    report["total_storage_bytes"] = report["extracted_bytes"] + report["archive_bytes"]
    for partition in ("train", "dev", "eval"):
        protocol, audio, _ = local_paths(root, partition)
        files = sorted(p for p in audio.iterdir() if p.is_file())
        file_names = {p.name for p in files}
        valid, malformed = [], []
        for line_number, line in enumerate(protocol.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = line.split()
            if len(row) != 5 or row[-1] not in {"bonafide", "spoof"} or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in row[1]):
                malformed.append(line_number)
            else:
                valid.append(row)
        ids = [row[1] for row in valid]
        missing = [key for key in ids if key + ".flac" not in file_names]
        rates, channels, failures = Counter(), Counter(), 0
        checked = files if all_headers else files[:3]
        for path in checked:
            try:
                info = sf.info(path)
                rates[info.samplerate] += 1
                channels[info.channels] += 1
            except (RuntimeError, OSError):
                failures += 1
        report["partitions"][partition] = {
            "audio_dir": str(audio), "protocol": str(protocol), "audio_files": len(files),
            "protocol_rows": len(valid), "class_counts": dict(Counter(row[-1] for row in valid)),
            "system_counts": dict(sorted(Counter(row[3] for row in valid).items())),
            "missing_protocol_audio": len(missing), "duplicate_protocol_ids": len(ids) - len(set(key.casefold() for key in ids)),
            "duplicate_audio_ids": len(files) - len({p.stem.casefold() for p in files}),
            "malformed_rows": len(malformed), "malformed_line_examples": malformed[:5],
            "unreferenced_audio": len(file_names - {key + ".flac" for key in ids}),
            "extensions": dict(Counter(p.suffix.lower() for p in files)), "audio_bytes": sum(p.stat().st_size for p in files),
            "headers_checked": len(checked), "header_failures": failures, "sample_rate_counts": dict(rates),
            "channel_counts": dict(channels), "representative_audio": str(files[0]) if files else None,
            "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest()}
    report["valid"] = all(not any(part[key] for key in ("missing_protocol_audio", "duplicate_protocol_ids", "duplicate_audio_ids", "malformed_rows", "header_failures")) for part in report["partitions"].values())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", default="data/raw/asvspoof2019/LA")
    p.add_argument("--all-headers", action="store_true")
    p.add_argument("--output")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    report = audit_dataset(a.dataset_root, a.all_headers)
    text = json.dumps(report, indent=2, allow_nan=False)
    if a.output:
        write_artifacts({a.output: text.encode()}, a.overwrite)
    print(text)
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
