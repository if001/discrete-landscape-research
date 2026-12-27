"""Compare common updates and the closest real-displacement pilot settings."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import save, trial
from experiments.E541.run import read_plan


def measured(task, method, seed, steps, root, methods, batch=None):
    options = methods[method]
    row = trial("E545", task, method, options["lr"], seed, steps, root, batch=batch)
    guide = json.loads((root / "E545" / row["run_id"] / "observations.json").read_text())
    sums = Counter()
    for entry in guide:
        sums.update({name: entry[name] for name in ("changed", "l1", "l2", "counter_moves")})
    return row | {"transitions": dict(sums), "bits": options["bits"], "threshold": options["threshold"]}


def locked(rows, methods):
    selected = {}
    for task in sorted({row["task"] for row in rows}):
        chosen = set()
        for family in ("current", "selected"):
            subset = [r for r in rows if r["task"] == task and methods[r["method"]]["family"] == family]
            standard = next(r for r in subset if r["bits"] == 4 and methods[r["method"]]["common"])
            reference = max(standard["transitions"]["l1"], 1e-12)
            for precision in sorted({r["bits"] for r in subset}):
                arms = [row for row in subset if row["bits"] == precision]
                chosen.add(next(row["method"] for row in arms if methods[row["method"]]["common"]))
                candidate = min(arms, key=lambda row: (
                    abs(math.log(max(row["transitions"]["l1"], 1e-12) / reference)),
                    row["curve"][-1]["nll"]))
                chosen.add(candidate["method"])
        selected[task] = sorted(chosen)
    return selected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("smoke", "pilot", "screen"))
    cli.add_argument("--drive-runs", type=Path, required=True)
    cli.add_argument("--pilot", type=Path)
    args = cli.parse_args()
    cfg = read_plan("E545")
    methods = cfg["methods"]
    if not methods:
        cli.error("Commit the E544-dependent E545 options first")
    with TemporaryDirectory(prefix="e545-") as scratch:
        root = Path(scratch)
        selected = {}
        if args.stage == "smoke":
            rows = [measured("D4", name, cfg["pilot_seed"], 4, root, methods, 2)
                    for name in methods if name.startswith("current") and name.endswith("T4")]
        elif args.stage == "pilot":
            rows = [measured(task, name, cfg["pilot_seed"], cfg["pilot_steps"], root, methods)
                    for task in cfg["tasks"] for name in methods]
            selected = locked(rows, methods)
        else:
            if args.pilot is None:
                cli.error("The screening stage requires the archived pilot")
            with ZipFile(args.pilot) as saved:
                selected = json.loads(saved.read("screen.json"))["selected"]
            rows = [measured(task, name, seed, cfg["screening_steps"], root, methods)
                    for task, names in selected.items() for name in names for seed in cfg["screening_seeds"]]
        save(args.drive_runs, "E545", args.stage, rows, root, selected=selected)
