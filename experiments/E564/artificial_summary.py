"""Compare the E564 regression with the existing E556 task-matched controls."""

import argparse
from pathlib import Path

from experiments.E551.run import read
from experiments.E562.train import ROOT
from lowbit_learning.lm.runner import write_json


def results(path, plan):
    rows = {}
    for file in sorted(path.glob("*/summary.json")):
        result = read(file)
        if result["step"] != plan["train_steps"] or result["failure"] is not None:
            continue
        if not (file.parent / "checkpoint.pt").is_file():
            raise ValueError(f"Missing checkpoint for {file.parent.name}")
        key = result["task"], result["seed"], result["method"], result["lr"]
        if key in rows:
            raise ValueError(f"Multiple completed runs for {key}")
        rows[key] = (file.parent.name, result["curve"][-1])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(ROOT / "configs/experiments/E556.json")
    outputs = args.drive / "runs"
    prior, current = (results(outputs / study, plan) for study in ("E556", "E564"))
    comparisons = []
    for task in plan["tasks"]:
        for seed in plan["seeds"]:
            paired = {
                "candidate": current[task, seed, "D-counter-rms", .05],
                "legacy_discrete": prior[task, seed, "D-counter", 3.2],
                "int4_rms": prior[task, seed, "D-counter-rms", .2],
                "adamw": prior[task, seed, "R0", .002],
            }
            if len({result["pairs"]["sha256"] for _, result in paired.values()}) != 1:
                raise ValueError(f"{task}/{seed} uses different intervention pairs")
            long = {name: value["context"]["distance_ge_4"]["accuracy"] for name, (_, value) in paired.items()}
            delta_nll = paired["candidate"][1]["nll"] - paired["legacy_discrete"][1]["nll"]
            deficit = long["legacy_discrete"] - long["candidate"]
            comparisons.append({"task": task, "seed": seed, "long_accuracy": long,
                "nll_increase": delta_nll, "long_accuracy_deficit": deficit,
                "pass": delta_nll <= plan["max_nll_increase"] and deficit <= plan["max_accuracy_deficit"],
                "runs": {name: {"id": run_id, "nll": point["nll"], "pairs": point["pairs"]}
                         for name, (run_id, point) in paired.items()}})
    write_json(args.output, comparisons)


if __name__ == "__main__":
    main()
