"""Run the fixed-width range-matched D-counter comparison."""

import argparse
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E552.run import plan_and_config
from lowbit_learning.lm.runner import execute


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "E562"
METHOD = "D-counter-rms"


def config_for(arm):
    plan = read(ROOT / "configs/experiments/E562.json")
    _, config, _ = plan_and_config()
    config["phase15"] = plan
    config["phase15_arm"] = arm
    config["train"].update(
        finer_matrix_grid=True,
        matrix_pulse={"width": plan["arms"][arm]["width"],
                      "signal_scale_multiplier": plan["signal_scale_multiplier"],
                      "epsilon": plan["epsilon"]},
    )
    config["budget"].update(main_tokens=plan["main_tokens"], smoke_updates=plan["smoke_updates"])
    return plan, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--arm", choices=("D8-small", "D8-wide", "D8-mid"), required=True)
    parser.add_argument("--stage", choices=("smoke", "main"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    plan, config = config_for(args.arm)
    if args.stage == "main" and args.device != "cuda":
        raise ValueError("Use Colab GPU for the main comparison")
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset manifest differs from the plan")
    if args.arm == "D8-mid":
        from experiments.E562.summarize import collect

        comparison = collect(args.drive / "runs")
        if not comparison["allow_mid"]:
            raise ValueError("D8-mid did not meet the preregistered diagnostic condition")
    if args.device == "cuda":
        torch.cuda.empty_cache()
    execute(config, EXPERIMENT, dataset, args.drive / "runs", METHOD, plan["seed"],
            plan["arms"][args.arm]["strength"], args.stage, args.device, args.resume)


if __name__ == "__main__":
    main()
