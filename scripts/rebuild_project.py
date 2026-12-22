"""Rebuild real datasets, models and evaluation reports from the official local LA tree."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", default="data/raw/asvspoof2019/LA")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    dataset = Path(a.dataset_root).resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset not found at {dataset}; provide the existing extracted LA folder")
    overwrite = ["--overwrite"] if a.overwrite else []
    commands = []
    previous = []
    for split, partition, suffix, count, augmented, filename in (
        ("train", "train", "trn", 600, 300, "train_features.csv"),
        ("validation", "dev", "trl", 300, 150, "validation_features.csv"),
        ("test", "eval", "trl", 200, 0, "final_test_v2_features.csv")):
        output = ROOT / "data" / "features" / filename
        command = ["scripts.generate_features", "--protocol", str(dataset / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{partition}.{suffix}.txt"),
                   "--audio-dir", str(dataset / f"ASVspoof2019_LA_{partition}" / "flac"),
                   "--split", split, "--per-class", str(count), "--augment-per-class", str(augmented),
                   "--output", str(output)]
        for path in previous:
            command += ["--exclude-csv", str(path)]
        commands.append(command)
        previous.append(output)
    commands += [["scripts.train_baselines"], ["scripts.calibrate_reliability"],
                 ["scripts.evaluate_model"], ["scripts.evaluate_reliability"]]
    report = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "dataset_root": str(dataset),
              "status": "running", "completed_steps": []}
    report_path = ROOT / "reports" / "rebuild_run.json"
    from src.artifacts import check_outputs
    check_outputs([report_path], a.overwrite)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    for command in commands:
        report_path.write_text(json.dumps(report, indent=2))
        print("Running " + " ".join(command), flush=True)
        result = subprocess.run([sys.executable, "-m", *command, *overwrite], cwd=ROOT)
        if result.returncode:
            report.update(status="failed", failed_step=command)
            report_path.write_text(json.dumps(report, indent=2))
            raise SystemExit(result.returncode)
        report["completed_steps"].append(command)
    report.update(status="complete", finished_at_utc=datetime.now(timezone.utc).isoformat())
    report_path.write_text(json.dumps(report, indent=2))
    print("Rebuild complete. Run: python -m streamlit run app.py", flush=True)


if __name__ == "__main__":
    main()
