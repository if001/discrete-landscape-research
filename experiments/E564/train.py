"""Confirm the frozen E563 winner and its matching fine-grid QAT reference."""

import argparse
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT, config_for
from lowbit_learning.lm.runner import execute


def load_plan(runs):
    plan = read(ROOT / "configs/experiments/E564.json")
    report = read(runs / plan["selection"])
    arm = plan["candidate"]
    if report["winner"] != arm:
        raise ValueError("The frozen E564 candidate differs from the E563 selection")
    chosen = report["rows"][arm]
    selected = Path(chosen["run"])
    if selected.parent.parent != runs or selected.parent.name != "E563":
        raise ValueError("Expected an E563 source run")
    metadata = read(selected / "config.json")
    return plan, metadata, chosen


def training_config(runs):
    plan, metadata, chosen = load_plan(runs)
    _, config = config_for(metadata["config"]["phase15_arm"])
    config["budget"].update(main_tokens=plan["main_tokens"], smoke_updates=plan["smoke_updates"])
    config["phase15_confirmation"] = {"plan": plan}
    return plan, config, metadata, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--arm", choices=("candidate", "qat"), required=True)
    parser.add_argument("--stage", choices=("smoke", "main"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    runs = args.drive / "runs"
    plan, config, prior, chosen = training_config(runs)
    if args.seed not in plan["seeds"]:
        raise ValueError("Seed is outside the frozen E564 comparison")
    config["phase15_confirmation"]["arm"] = args.arm
    if args.arm == "candidate":
        if "matrix_width_switch" in prior["config"]["train"]:
            config["train"]["matrix_width_switch"] = prior["config"]["train"]["matrix_width_switch"]
        method, rate = prior["training_identity"]["method"], prior["training_identity"]["rate"]
        resume = args.resume
        if args.seed == plan["seeds"][0] and args.stage == "main":
            if chosen["done"]["tokens"] >= config["budget"]["main_tokens"]:
                raise ValueError("Use the existing matching E563 selection checkpoint for this seed")
            resume = resume or Path(chosen["done"]["final_checkpoint"])
    else:
        config["train"].pop("matrix_pulse")
        method, rate = "R1", plan["qat_rate"]
        existing = plan["qat_sources"].get(str(args.seed))
        resume = args.resume or (Path(read(runs / existing / "done.json")["final_checkpoint"]) if existing else None)
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset manifest differs from the plan")
    torch.cuda.empty_cache()
    execute(config, "E564", dataset, runs, method, args.seed, rate, args.stage, "cuda", resume)


if __name__ == "__main__":
    main()
