"""Check one supported non-global signal with paired SR and counter transitions."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import config, save, trial


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-runs", type=Path, required=True)
    p.add_argument("--gate", type=Path, required=True)
    args = p.parse_args()
    gate = json.loads(args.gate.read_text())
    candidates = [row for row in gate["records"] if row["experiment"] in ("E535", "E536", "E538") and row["eligible"]]
    if candidates:
        candidate = min(candidates, key=lambda row: (row["experiment"] != "E536",
                        -row["tasks"]["D4"]["long_acc"], row["tasks"]["D4"]["median"]["nll"]))
        primary, rates = candidate["method"], candidate["rates"]
        plan = config()["plan"]
        with tempfile.TemporaryDirectory(prefix="phase10-d-combination-") as scratch:
            runs = Path(scratch)
            rows = [trial("E537", task, method, rates[task], plan["pilot_seed"], plan["pilot_steps"], runs)
                    for task in plan["tasks"] for method in (primary, primary + "-counter")]
            save(args.drive_runs, "E537", "local-signal", rows, runs)
    else:
        print("No C, B, or E signal passed screening.")
