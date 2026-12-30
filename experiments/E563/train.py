"""Continue the same E562 checkpoint with fixed or reduced matrix pulse width."""

import argparse
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.summarize import collect
from experiments.E562.train import METHOD, ROOT, config_for
from lowbit_learning.lm.runner import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--arm", choices=("fixed", "narrower"), required=True)
    parser.add_argument("--stage", choices=("smoke", "main"), required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    switch_plan = read(ROOT / "configs/experiments/E563.json")
    runs = args.drive / "runs"
    result = collect(runs)
    selected = result["selected"]
    if selected != switch_plan["source_arm"]:
        raise ValueError("The fixed E563 source arm must pass the E562 gate")
    plan, config = config_for(selected)
    config["phase15_continuation"] = {"plan": switch_plan, "arm": args.arm}
    config["budget"].update(main_tokens=switch_plan["main_tokens"], smoke_updates=switch_plan["smoke_updates"])
    if args.arm == "narrower":
        config["train"]["matrix_width_switch"] = {
            "start_tokens": plan["main_tokens"], "new_width": switch_plan["new_width"],
            "new_strength": switch_plan["new_strength"]}
    prior_run = Path(result["rows"][selected]["run"])
    prior = read(prior_run / "done.json")
    checkpoint = args.resume or Path(prior["final_checkpoint"])
    if args.resume and args.resume.parent.parent != runs / "E563":
        raise ValueError("An explicit resume must refer to a checkpoint within E563")
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset manifest differs from the plan")
    torch.cuda.empty_cache()
    execute(config, "E563", dataset, runs, METHOD, plan["seed"], plan["arms"][selected]["strength"],
            args.stage, "cuda", checkpoint)


if __name__ == "__main__":
    main()
