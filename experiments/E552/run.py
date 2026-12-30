"""Compare fixed-rate and tensor-RMS D-counter at matched token budgets."""

import argparse
import json
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import artifacts, read
from lowbit_learning.lm.runner import execute


ROOT = Path(__file__).resolve().parents[2]
FIXED = "D-counter"
ADAPTIVE = "D-counter-rms"


def plan_and_config():
    plan = read(ROOT / "configs/experiments/E552.json")
    config = read(ROOT / "configs/experiments" / plan["base_config"])
    window = plan["change_rate_match"]
    steps = list(range(window["first_update"], window["last_update"] + 1, window["stride"]))
    config["budget"].update(smoke_updates=plan["smoke_updates"],
                            pilot_tokens=plan["pilot_tokens"], main_tokens=plan["confirmation_tokens"])
    config["train"].update(pilot_validation_tokens=[1000000, plan["pilot_tokens"]],
                           counter_diagnostics=True, minimum_code_rms=plan["minimum_code_rms"])
    config["train"]["diagnostic_updates"] = sorted(set(config["train"]["diagnostic_updates"] + steps))
    config["phase13"] = plan
    return plan, config, steps


def matching_statistics(folder, steps):
    data = {d["step"]: d for d in read(folder / "diagnostics.json")}
    moves = elements = 0
    for step in steps:
        for r in data[step]["per_tensor"].values():
            moves += r["moved_count"]
            elements += r["elements"]
    return moves / elements


def comparison(runs, plan, stage, conditions, seed, steps):
    rows = []
    expected = None
    for method, rate in conditions:
        row, _ = artifacts(runs, plan, stage, method, seed, rate, "E552")
        if row is None:
            raise ValueError(f"Missing {stage} result for {method} {rate}")
        if "failed" in row:
            rows.append({"method": method, "rate": rate, **row})
            continue
        positions = [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in row["curve"]]
        if expected is None:
            expected = positions
        if expected != positions:
            raise ValueError("Evaluation positions differ between comparison conditions")
        folder = runs / "E552" / row["run_id"]
        rows.append({"method": method, "rate": rate, "window_change_fraction": matching_statistics(folder, steps), **row})
    fixed = rows[0].get("window_change_fraction", 0)
    if not fixed:
        raise ValueError("Fixed-rate control has no measured code moves")
    for row in rows:
        if "failed" not in row:
            row["relative_window_change"] = row["window_change_fraction"] / fixed - 1
            row["change_matched"] = abs(row["relative_window_change"]) <= plan["change_rate_match"]["relative_tolerance"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "pilot", "select", "main", "summary"), required=True)
    args = parser.parse_args()
    plan, config, steps = plan_and_config()
    if torch.cuda.get_device_name() != plan["gpu"]:
        raise ValueError("The runtime GPU differs from the planned GPU")
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset manifest differs from the experiment plan")
    runs = args.drive / "runs"
    stage = {"select": "pilot", "summary": "main"}.get(args.stage, args.stage)
    strengths = plan["strengths"]
    if stage == "smoke":
        strengths = strengths[1:2]
    if stage == "main":
        strengths = [plan["selected_strength"]]
    conditions = [(FIXED, plan["control_rate"])] + [(ADAPTIVE, value) for value in strengths]
    seed = plan["confirmation_seed"] if stage == "main" else plan["pilot_seed"]
    if args.stage in ("select", "summary"):
        rows = comparison(runs, plan, stage, conditions, seed, steps)
        result = {"conditions": rows}
        if args.stage == "select":
            candidates = [row for row in rows[1:] if "failed" not in row]
            result["selected_strength"] = min(candidates, key=lambda row: (row["curve"][-1]["nll"], row["rate"]))["rate"]
        print(json.dumps(result, allow_nan=False))
        return
    for method, rate in conditions:
        data, resume = artifacts(runs, plan, stage, method, seed, rate, "E552")
        if data is None:
            try:
                torch.cuda.empty_cache()
                execute(config, "E552", dataset, runs, method, seed, rate, stage, "cuda", resume)
            except FloatingPointError as failure:
                print(f"{method} {rate} failed: {failure}", flush=True)


if __name__ == "__main__":
    main()
