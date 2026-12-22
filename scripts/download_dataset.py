"""Download and verify the official ASVspoof 2019 LA archive into this project."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import urllib.error
import zipfile

BASE = "https://zenodo.org/records/6906306/files/"
MD5 = "30c98f11d8b2bc21f2c257bfd78bb5c5"


def download(url, target):
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "VoiceDeepfakeResearch/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                if response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected resume range")
                    mode = "ab"
                else:
                    offset, mode = 0, "wb"
                total = offset + int(response.headers.get("Content-Length", 0))
                last = time.monotonic()
                with partial.open(mode) as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                        offset += len(chunk)
                        if time.monotonic() - last >= 10:
                            print(f"{target.name}: {offset / 1e9:.3f} / {total / 1e9:.3f} GB", flush=True)
                            last = time.monotonic()
                if total and offset != total:
                    raise OSError("Incomplete download")
            partial.replace(target)
            return
        except (OSError, urllib.error.URLError) as exc:
            print(f"Download attempt {attempt + 1} failed: {exc}", flush=True)
            if attempt == 4:
                raise
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default="data/raw/asvspoof2019")
    a = p.parse_args()
    root = Path(a.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "LA.zip"
    if not archive.exists() and shutil.disk_usage(root).free < 20_000_000_000:
        raise OSError("At least 20 GB free space is required for download and extraction")
    for name in ("LICENSE_text.txt", "README.txt"):
        if not (root / name).exists():
            download(BASE + name + "?download=1", root / name)
    if not archive.exists():
        download(BASE + "LA.zip?download=1", archive)
    print("Verifying official MD5 checksum...", flush=True)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != MD5:
        raise ValueError("Archive checksum mismatch; downloaded file was preserved for inspection")
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        for member in members:
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root) or ":" in member.filename or "\\" in member.filename:
                raise ValueError("Unsafe archive path")
        for index, member in enumerate(members):
            target = root / member.filename
            if not target.exists() or (not member.is_dir() and target.stat().st_size != member.file_size):
                z.extract(member, root)
            if (index + 1) % 10000 == 0:
                print(f"Extracted {index + 1}/{len(members)} entries", flush=True)
    (root / "download_manifest.json").write_text(json.dumps({"source": BASE + "LA.zip",
        "md5": digest, "archive_bytes": archive.stat().st_size, "archive_entries": len(members)}, indent=2))
    print(f"Dataset ready at {root / 'LA'}", flush=True)


if __name__ == "__main__":
    main()
