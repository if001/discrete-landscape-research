"""Evaluate representative pulse and counter settings at matched expected virtual movement."""

import argparse
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E572.run import setup, summary
from lowbit_learning.lm.runner import execute, write_json


def config_for(arm):
    plan = read(ROOT / "configs/experiments/E576.json")
    reference_plan, source, config, method, rate = setup("P15", plan["tokens"])
    config["train"].pop("matrix_width_switch")
    if arm != "A":
        parameters = plan["arms"][arm]
        if parameters["width"] != parameters["threshold"] * 4:
            raise ValueError("Width divided by threshold must match P15")
        config["train"]["matrix_pulse"].update(parameters)
    config["train"]["compute_accounting"] = True
    config["phase18_pulse"] = {"arm": arm, "plan": plan}
    config.pop("phase17_scale")
    return plan, reference_plan, source, config, method, rate


def compare(row, base):
    current, reference = row["config"]["training_identity"], base["config"]["training_identity"]
    candidate_pulse = current["matrix_pulse"]
    reference_pulse = reference["matrix_pulse"]
    for key in ("epsilon", "signal_scale_multiplier"):
        if candidate_pulse[key] != reference_pulse[key]:
            raise ValueError("Signal generation changed")
    exclude = {"matrix_pulse", "matrix_width_switch"}
    if {key: v for key, v in current.items() if key not in exclude} != {
            key: v for key, v in reference.items() if key not in exclude}:
        raise ValueError("E576 and its reference have different training conditions")
    for key in ("scales", "centers", "initial_quantization"):
        if row["config"][key] != base["config"][key]:
            raise ValueError(f"Initial model differs in {key}")
    differences = []
    for candidate, control in zip(row["done"]["curve"], base["done"]["curve"], strict=True):
        for key in ("step", "tokens", "evaluation_tokens"):
            if candidate[key] != control[key]:
                raise ValueError(f"Mismatched comparisons: {key}")
        differences.append({"step": candidate["step"], "tokens": candidate["tokens"],
                            "compute": candidate["compute"], "reference": control["nll"],
                            "candidate": candidate["nll"], "gain": control["nll"] - candidate["nll"]})
    return differences


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--arm", choices=("A", "B", "C"), required=True)
    cli.add_argument("--stage", choices=("smoke", "main"), required=True)
    cli.add_argument("--seed", type=int, default=5480)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan, reference_plan, source, config, method, rate = config_for(args.arm)
    if args.seed not in (plan["seed"], plan["confirmation_seed"]):
        raise ValueError("Unexpected seed")
    runs = args.drive / "runs"
    data = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if data.name != source["dataset_sha256"]:
        raise ValueError("Wrong dataset")
    torch.cuda.empty_cache()
    run = execute(config, "E576", data, runs, method, args.seed, rate, args.stage, "cuda", args.resume)
    row = {"run": str(run), "done": read(run / "done.json"), "config": read(run / "config.json"),
           "progress": read(run / "progress.json"), "diagnostics": read(run / "diagnostics.json")}
    if args.seed == plan["seed"] and args.stage == "main" and args.arm != "A":
        base = summary(runs, reference_plan, args.seed, plan["tokens"])["rows"]["P15"]
        row["base_run"] = base["run"]
        row["differences"] = compare(row, base)
        row["qualifies"] = row["differences"][-1]["gain"] >= plan["nll_improvement"]
    write_json(args.output, row)


if __name__ == "__main__":
    main()
