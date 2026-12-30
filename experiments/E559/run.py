"""Branch the E552 8M checkpoint into fixed cosine strength decay."""

import argparse
import json
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import artifacts, read
from experiments.E552.run import plan_and_config
from lowbit_learning.lm.runner import execute


ROOT = Path(__file__).resolve().parents[2]
METHOD = "D-counter-rms"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--stage", choices=("smoke", "main", "summary"), required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E559.json")
    _, config, _ = plan_and_config()
    config["phase14"] = plan
    config["train"]["strength_schedule"] = plan["strength_schedule"]
    config["budget"]["main_tokens"] = plan["main_tokens"]
    config["budget"]["pilot_tokens"] = plan["smoke_stop_tokens"]
    if torch.cuda.get_device_name() != plan["gpu"]:
        raise ValueError("Incorrect GPU")
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset identity differs")
    runs = args.drive / "runs"
    seed, rate = plan["seed"], plan["strength"]
    original = read(runs / "E552" / plan["source_e552"] / "done.json")
    control_folder = runs / "E554" / plan["constant_e554"]
    reference = read(control_folder / "done.json")
    control = read(control_folder / "config.json")
    if control["resume"] != original["final_checkpoint"]:
        raise ValueError("The fixed control was not continued from the same checkpoint")
    stage = "pilot" if args.stage == "smoke" else "main"
    data, resume = artifacts(runs, plan, stage, METHOD, seed, rate, "E559")
    if data is None and args.stage != "summary":
        path = execute(config, "E559", dataset, runs, METHOD, seed, rate, stage, "cuda",
                       resume or Path(original["final_checkpoint"]))
        data = read(path / "done.json")
    if data is None:
        raise ValueError("Missing completed E559 run")
    if args.stage == "summary":
        positions = lambda row: [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in row["curve"]]
        if positions(data) != positions(reference):
            raise ValueError("The continuation and control have different assessment positions")
        print(json.dumps({"decay": data, "constant": reference}, allow_nan=False))


if __name__ == "__main__":
    main()
