"""Run or summarize the E553 CPU regression in Colab."""

import argparse
import json
from pathlib import Path

from experiments.E533.screen import trial
from experiments.E541.run import read_plan


def read(path):
    return json.loads(path.read_text())


def existing(root):
    rows = {}
    for file in sorted(root.glob("*/summary.json")):
        row = read(file)
        budget = read(file.parent / "config.json")["arguments"]["steps"]
        if row["task"] == "D2":
            audit = file.parent / "frequency-slices.json"
            if not audit.is_file():
                continue
            row["transition_validation"] = read(audit)
        rows[row["task"], row["method"], row["seed"], row["lr"], budget] = row | {"run_id": file.parent.name}
    return rows


def conditions(cfg, stage, tasks):
    candidate = "D-counter-rms"
    if stage == "smoke":
        return [("D1", method, cfg["pilot_seed"], rate, 8)
                for method, rate in (("R0", cfg["reference_rates"]["R0"]),
                                     ("D-counter", cfg["reference_rates"]["D-counter"]),
                                     (candidate, cfg["candidate_strengths"][0]))]
    if stage == "pilot":
        return [(task, candidate, cfg["pilot_seed"], rate, cfg["pilot_steps"])
                for task in tasks for rate in cfg["candidate_strengths"]]
    steps = cfg["extended_steps"] if stage == "extend" else cfg["main_steps"]
    return [(task, method, seed, rate, steps) for task in tasks
            for method, rate in (("R0", cfg["reference_rates"]["R0"]),
                                 ("D-counter", cfg["reference_rates"]["D-counter"]),
                                 (candidate, cfg["selected_strengths"][task]))
            for seed in cfg["seeds"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=("smoke", "pilot", "main", "extend", "select", "gate", "summary"))
    parser.add_argument("--tasks", nargs="+", choices=("D2", "D3", "D4"))
    args = parser.parse_args()
    cfg = read_plan("E553")
    tasks = args.tasks or cfg["tasks"]
    rows = existing(args.runs / "E553")
    stage = {"select": "pilot", "gate": "main", "summary": "main"}.get(args.stage, args.stage)
    cases = conditions(cfg, stage, tasks)
    if args.stage == "select":
        picked = {}
        for task in tasks:
            finalists = [rows[key] for key in cases if key[0] == task and rows[key]["failure"] is None]
            picked[task] = min(finalists, key=lambda row: (row["curve"][-1]["nll"], row["lr"]))["lr"]
        print(json.dumps(picked))
        return
    if args.stage == "gate":
        decision = {}
        rule = cfg["extension"]
        for task in ("D3", "D4"):
            recent = []
            for key in cases:
                if key[:2] != (task, "D-counter-rms"):
                    continue
                row = rows[key]
                if row["failure"] is not None:
                    continue
                a, b = row["curve"][-2:]
                old = a["context"]["distance_ge_4"]["accuracy"]
                new = b["context"]["distance_ge_4"]["accuracy"]
                if new < rule["long_accuracy_below"] and (
                        a["nll"] - b["nll"] >= rule["nll_drop"] or new - old >= rule["long_accuracy_gain"]):
                    recent.append(row["seed"])
            decision[task] = {"still_training_seeds": recent, "extend": len(recent) >= rule["minimum_seeds"]}
        print(json.dumps(decision))
        return
    if args.stage == "summary":
        result = [rows[key] for key in cases]
        for key in conditions(cfg, "extend", tasks):
            if key in rows:
                result.append(rows[key])
        print(json.dumps(result, allow_nan=False))
        return
    for task, method, seed, rate, steps in cases:
        if (task, method, seed, rate, steps) in rows:
            continue
        trial("E553", task, method, rate, seed, steps, args.runs, interval=cfg["validation_interval"])


if __name__ == "__main__":
    main()
