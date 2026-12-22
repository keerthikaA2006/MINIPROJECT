"""Run the approved local reconstruction stages, stopping on failure."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    stages = []
    started = time.time()
    with (root / "reports/full_regeneration.log").open("w", encoding="utf-8") as log:
        for line in (root / "docs/full_regeneration_commands.ps1").read_text().splitlines():
            if line.startswith("Invoke-ProjectPython -m compileall"):
                break
            if not line.startswith("Invoke-ProjectPython -m "):
                continue
            args = shlex.split(line)[1:]
            args = ["data/raw/asvspoof2019/LA" if a == "$datasetRoot" else a for a in args]
            command = [sys.executable, *args]
            log.write("\nCOMMAND: " + shlex.join(command) + "\n")
            log.flush()
            tick = time.time()
            result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            stages.append({"command": command, "exit_code": result.returncode, "elapsed_seconds": time.time()-tick})
            (root / "reports/full_regeneration_run.json").write_text(json.dumps({"elapsed_seconds":time.time()-started,"stages":stages},indent=2))
            if result.returncode:
                raise SystemExit(result.returncode)
    print("Completed all production stages.")
