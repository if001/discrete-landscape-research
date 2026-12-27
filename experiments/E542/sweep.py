"""Prioritize transition controls with matched pilot update rates."""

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


def measured_trial(task, method, rate, seed, steps, root, batch=None):
    row = trial("E542", task, method, rate, seed, steps, root, batch=batch)
    path = root / "E542" / row["run_id"] / "observations.json"
    trace = json.loads(path.read_text())
    stats = {name: sum(t.get(name, 0) for t in trace) for name in
             ("changed", "l1", "l2", "counter_nonzero", "cancellations", "counter_moves")}
    counts = Counter()
    for observation in trace:
        counts.update(observation["changed_by_parameter"])
    return row | {"transitions": stats, "moved_by_parameter": dict(counts)}


def distance(row, target):
    current, baseline = row["transitions"], target["transitions"]
    return sum(abs(math.log(max(current[key], 1e-9) / max(baseline[key], 1e-9))) for key in ("changed", "l1"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive-runs", type=Path, required=True)
    cli.add_argument("stage", choices=("smoke", "pilot", "fixed", "matched"))
    cli.add_argument("--pilot", type=Path, help="Archived pilot run set for the matched stage")
    args = cli.parse_args()
    study = read_plan("E542")
    base = study["fixed_rate"]
    methods = study["methods"]
    tasks = ["D4"] if args.stage == "smoke" else study["tasks"]
    chosen = {}
    if args.stage == "matched":
        if args.pilot is None:
            cli.error("The matched stage requires --pilot")
        with ZipFile(args.pilot) as src:
            chosen = json.loads(src.read("screen.json"))["matched_rates"]
    with TemporaryDirectory(prefix="e542-") as temp:
        root = Path(temp)
        rows = []
        for task in tasks:
            if args.stage in ("smoke", "pilot"):
                steps = 4 if args.stage == "smoke" else study["pilot_steps"]
                seeds = [study["pilot_seed"]]
                rates = {name: [base] if args.stage == "smoke" else
                         [base, *options.get("match_rates", options.get("extra_rates", []))]
                         for name, options in methods.items()}
            else:
                steps, seeds = study["screening_steps"], study["screening_seeds"]
                rates = {name: [base] for name in methods if name != "counter-T1"}
                if args.stage == "matched":
                    rates = {name: [rate] for name, rate in chosen[task].items() if rate != base}
            for name, options in rates.items():
                for rate in options:
                    for seed in seeds:
                        rows.append(measured_trial(task, name, rate, seed, steps, root,
                                                   batch=2 if args.stage == "smoke" else None))
        if args.stage == "pilot":
            for task in tasks:
                choices = [row for row in rows if row["task"] == task]
                target = next(row for row in choices if row["method"] == "counter-T4")
                matched = {name: min((row for row in choices if row["method"] == name),
                                     key=lambda row: distance(row, target))["lr"]
                           for name in ("immediate-clipped", "thinned-immediate")}
                for name in ("counter-T2", "counter-T7"):
                    matched[name] = min((row for row in choices if row["method"] == name),
                                        key=lambda row: row["curve"][-1]["nll"])["lr"]
                chosen[task] = matched
        if rows:
            save(args.drive_runs, "E542", args.stage, rows, root, matched_rates=chosen)


if __name__ == "__main__":
    main()
