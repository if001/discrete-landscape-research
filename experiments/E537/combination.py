"""Check the C signal with paired SR and counter transitions on the pilot seed."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import config, save, trial


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-runs", type=Path, required=True)
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--c-pilot", type=Path, required=True)
    args = p.parse_args()
    gate = json.loads(args.gate.read_text())
    candidates = [row for row in gate["records"] if row["experiment"] == "E536" and row["eligible"]]
    if candidates:
        primary = min(candidates, key=lambda row: row["tasks"]["D4"]["median"]["nll"])["method"]
        counter = "C-counter" if primary == "C-block" else "C-matrix-counter"
        plan = config()["plan"]
        with ZipFile(args.c_pilot) as archive:
            rates = json.loads(archive.read("screen.json"))["selected"]
        with tempfile.TemporaryDirectory(prefix="phase10-d-combination-") as scratch:
            runs = Path(scratch)
            rows = [trial("E537", task, method, rates[task][primary], plan["pilot_seed"], plan["pilot_steps"], runs)
                    for task in plan["tasks"] for method in (primary, counter)]
            save(args.drive_runs, "E537", "c-signal", rows, runs)
    else:
        print("No C signal passed screening.")
