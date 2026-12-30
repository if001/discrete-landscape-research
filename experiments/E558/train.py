"""Compare QAT and RMS D-counter on a finer, range-matched matrix grid."""

import argparse
import json
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import artifacts, read
from experiments.E552.run import plan_and_config
from lowbit_learning.lm.runner import execute


ROOT = Path(__file__).resolve().parents[2]
ADAPTIVE = "D-counter-rms"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--stage", choices=("smoke", "pilot", "select", "main", "summary"), required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E558.json")
    train = plan["training"]
    _, cfg, _ = plan_and_config()
    cfg["phase14"] = plan
    cfg["train"].update(finer_matrix_grid=True, pilot_validation_tokens=[1000000, 2000000, train["pilot_tokens"]])
    cfg["budget"].update(pilot_tokens=train["pilot_tokens"], main_tokens=train["main_tokens"])
    if torch.cuda.get_device_name() != plan["gpu"]:
        raise ValueError("Incorrect GPU for the grid comparison")
    dataset = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Data identity differs")
    runs = args.drive / "runs"
    seed = train["seed"]
    stage = {"select": "pilot", "summary": "main"}.get(args.stage, args.stage)
    if stage == "pilot":
        conditions = [(ADAPTIVE, x) for x in train["strengths"]]
    else:
        conditions = [("R1", train["qat_rate"]), (ADAPTIVE, train.get("selected_strength", train["strengths"][-1]))]
    rows = []
    for method, rate in conditions:
        record, resume = artifacts(runs, plan, stage, method, seed, rate, "E558")
        if record is None and args.stage not in ("select", "summary"):
            if stage == "main" and method == ADAPTIVE and resume is None:
                pilot, _ = artifacts(runs, plan, "pilot", method, seed, rate, "E558")
                if pilot is None or "failed" in pilot:
                    raise ValueError("Missing selected pilot checkpoint")
                resume = Path(pilot["final_checkpoint"])
            try:
                torch.cuda.empty_cache()
                folder = execute(cfg, "E558", dataset, runs, method, seed, rate, stage, "cuda", resume)
                record = read(folder / "done.json")
            except FloatingPointError as e:
                print(f"{method} {rate} stopped: {e}", flush=True)
                continue
        if record is None:
            raise ValueError(f"Missing grid result for {method} {rate}")
        rows.append({"method": method, "rate": rate, **record})
    if args.stage == "select":
        valid = [row for row in rows if "failed" not in row]
        chosen = min(valid, key=lambda row: (row["curve"][-1]["nll"], row["rate"]))
        print(json.dumps({"rows": rows, "selected_strength": chosen["rate"]}, allow_nan=False))
    if args.stage == "summary":
        for experiment, run_id, method in train["reference"]:
            path = runs / experiment / run_id
            record = read(path / "done.json")
            curve = [p for p in record["curve"] if p["tokens"] <= train["main_tokens"] + 6144]
            rows.append({"run_id": run_id, "method": method, "curve": curve})
        end = {(row["curve"][-1]["tokens"], row["curve"][-1]["evaluation_tokens"])
               for row in rows if "failed" not in row}
        if len(end) != 1:
            raise ValueError("Final evaluation budgets differ")
        print(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
