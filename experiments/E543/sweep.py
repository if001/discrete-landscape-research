"""Run fixed signal pilots, then tune and screen a small set per family."""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import save, trial
from experiments.E541.run import read_plan


def measured(task, method, rate, seed, steps, work, batch=None):
    row = trial("E543", task, method, rate, seed, steps, work, batch=batch)
    trace = json.loads((work / "E543" / row["run_id"] / "observations.json").read_text())
    signal = Counter()
    updates = Counter()
    for sample in trace:
        signal.update(sample["signal_counts"])
        updates.update({key: sample[key] for key in ("changed", "l1", "l2", "cancellations", "counter_moves")})
    return row | {"signal": dict(signal), "transitions": dict(updates)}


def nll(row):
    return row["curve"][-1]["nll"]


def joint(rows, name, rate, baseline):
    subset = [row for row in rows if row["method"] == name and row["lr"] == rate]
    if not subset or any(row["failure"] for row in subset):
        return float("inf")
    return statistics.mean(nll(row) - baseline[row["task"]] for row in subset)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive-runs", type=Path, required=True)
    cli.add_argument("stage", choices=("smoke", "pilot", "screen"))
    cli.add_argument("--pilot", type=Path)
    args = cli.parse_args()
    study = read_plan("E543")
    methods, base, tasks = study["methods"], study["fixed_rate"], study["tasks"]
    with TemporaryDirectory(prefix="e543-") as scratch:
        runs = Path(scratch)
        chosen = {}
        if args.stage == "smoke":
            representatives = ("grad-fp32", "grad-int2", "prob-4level", "sign-fixed", "sign-group")
            rows = [measured("D4", method, base, study["pilot_seed"], 4, runs, 2) for method in representatives]
        elif args.stage == "pilot":
            def pilot(method, rate):
                return [measured(task, method, rate, study["pilot_seed"], study["pilot_steps"], runs) for task in tasks]
            rows = [row for name in methods if name != "prob-8level" for row in pilot(name, base)]
            baseline = {row["task"]: nll(row) for row in rows if row["method"] == "grad-fp32"}
            if joint(rows, "prob-4level", base, baseline) > study["allow_prob_8level_after_nll_gap"]:
                rows.extend(pilot("prob-8level", base))
            available = {row["method"] for row in rows}
            chosen["grad-fp32"] = [base]
            families = (("grad",), ("prob",), ("sign", "group"))
            for family in families:
                eligible = [name for name, info in methods.items() if name in available and
                            info["signal"] in family and name != "sign-deterministic"]
                if "sign" in family:
                    fixed = min((name for name in eligible if name.startswith("sign-fixed")),
                                key=lambda name: joint(rows, name, base, baseline))
                    eligible = [name for name in eligible if not name.startswith("sign-fixed") or name == fixed]
                ordered = sorted(eligible, key=lambda name: (joint(rows, name, base, baseline),
                                                              methods[name]["signal_bits"], name))
                for name in ordered[:study["max_per_family"]]:
                    rates = [base]
                    if methods[name]["signal"] in ("grad", "prob", "group"):
                        rates += study["rate_candidates"]
                        for rate in study["rate_candidates"]:
                            rows.extend(pilot(name, rate))
                    best = min(rates, key=lambda rate: joint(rows, name, rate, baseline))
                    chosen[name] = sorted({base, best})
        else:
            if args.pilot is None:
                cli.error("The screening stage requires --pilot")
            with ZipFile(args.pilot) as file:
                chosen = json.loads(file.read("screen.json"))["selected_rates"]
            rows = [measured(task, name, rate, seed, study["screening_steps"], runs)
                    for task in tasks for name, rates in chosen.items()
                    for rate in rates for seed in study["screening_seeds"]]
        save(args.drive_runs, "E543", args.stage, rows, runs, selected_rates=chosen)


if __name__ == "__main__":
    main()
