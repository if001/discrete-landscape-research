"""Isolate fixed-grid Norm/bias AdamW from the unchanged P15 matrix transition."""

import argparse
from functools import partial
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT, config_for
from experiments.E575.run import QATLearner
from lowbit_learning.lm.phase19 import MatchedDiscreteLearner
from lowbit_learning.lm.runner import execute, write_json


def configuration(experiment, arm, updates, seed):
    source, config = config_for("D8-wide")
    config["train"]["compute_accounting"] = True
    batch = config["train"]["batch_sequences"]
    context = config["model"]["context"]
    config["budget"].update(main_updates=updates, main_tokens=updates * batch * context + 1)
    config["phase19"] = {"experiment": experiment, "arm": arm, "seed": seed}
    config["train"]["memory_profile"] = f"{experiment}-{arm}"
    return source, config


def matching_runs(runs, experiment, config, stage):
    for path in sorted((runs / experiment).glob(f"*-{stage}-*/config.json"), reverse=True):
        if read(path)["config"] == config:
            yield path.parent


def launch_case(args, experiment, source, config, method, seed, rate, factory, *, initial_resume=None):
    data = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if data.name != source["dataset_sha256"]:
        raise ValueError("Wrong data manifest")
    runs = args.drive / "runs"
    resume, furthest = initial_resume, -1
    for folder in matching_runs(runs, experiment, config, args.stage):
        if (folder / "done.json").exists():
            return folder
        if args.stage == "main" and (folder / "progress.json").is_file():
            progress = read(folder / "progress.json")
            checkpoint = progress["last_checkpoint"]
            if checkpoint and Path(checkpoint).is_file() and progress["step"] > furthest:
                resume, furthest = Path(checkpoint), progress["step"]
    torch.cuda.empty_cache()
    return execute(config, experiment, data, runs, method, seed, rate, args.stage, args.device,
                   resume, learner_factory=factory)


def record(folder):
    return {"run": str(folder), "done": read(folder / "done.json"),
            "config": read(folder / "config.json"), "progress": read(folder / "progress.json")}


def aligned(rows, *, initial=True):
    keys = ("step", "tokens", "evaluation_tokens", "compute")
    curves = [row["done"]["curve"] for row in rows]
    for points in zip(*curves, strict=True):
        if len({tuple(str(p[key]) for key in keys) for p in points}) != 1:
            raise ValueError("Unmatched compute or evaluation position")
    for row in rows[1:]:
        for key in ("scales", "centers", "initial_quantization"):
            if row["config"][key] != rows[0]["config"][key]:
                raise ValueError(f"Initial quantization differs: {key}")
    initial_nlls = [curve[0]["nll"] for curve in curves]
    if initial and max(initial_nlls) - min(initial_nlls) > 1e-5:
        raise ValueError("Initial validation NLL differs across the arms")


def paired_factories(config, vector_rate):
    return (MatchedDiscreteLearner,
            partial(MatchedDiscreteLearner, vector_rate=vector_rate,
                    warmup=config["train"]["warmup_updates"]),
            QATLearner)


def check_grid(config, plan, device):
    common = {"finer_matrix_grid": True, "minimum_code_rms": config["train"]["minimum_code_rms"],
              "matrix_pulse": config["train"]["matrix_pulse"]}
    factories = paired_factories(config, plan["vector_rate"])
    a, b = [factory(config["model"], plan["seed"], "D-counter-rms", plan["matrix_rate"], device, **common)
            for factory in factories[:2]]
    q = factories[2](config["model"], plan["seed"], "R1", plan["vector_rate"], device, finer_matrix_grid=True)
    wa, wb = (learner.discrete_weights(gradients=False) for learner in (a, b))
    for name, source in wa.items():
        if not torch.equal(source, wb[name]) or not torch.equal(source, dict(q.model.named_parameters())[name]):
            raise ValueError(f"Initial decoded values differ in {name}")
    return {"matrix_tensors": len(a.tensor_bounds), "parameters": a.parameters,
            "vector_elements": sum(v.numel() for v in b.master_weights.values())}


def arguments(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--stage", choices=("smoke", "main"), required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--output", type=Path, required=True)
    return cli.parse_args()


def main():
    args = arguments(__doc__)
    plan = read(ROOT / "configs/experiments/E580.json")
    _, base = configuration("E580", "A", plan["updates"], plan["seed"])
    device = torch.device(args.device)
    grid = check_grid(base, plan, device)
    if grid["parameters"] != plan["expected_parameters"]:
        raise ValueError("Unexpected model size")
    rows = {}
    for arm, factory in zip(("A", "B", "QAT"), paired_factories(base, plan["vector_rate"]), strict=True):
        source, config = configuration("E580", arm, plan["updates"], plan["seed"])
        config["budget"]["smoke_updates"] = plan["smoke_updates"]
        method, rate = "D-counter-rms", plan["matrix_rate"]
        if arm == "QAT":
            config["train"].pop("matrix_pulse")
            method, rate = "R1", plan["vector_rate"]
        elif arm == "B":
            config["phase19"]["vector_rate"] = plan["vector_rate"]
        rows[arm] = record(launch_case(args, "E580", source, config, method, plan["seed"], rate, factory))
    aligned(list(rows.values()))
    gain = rows["A"]["done"]["curve"][-1]["nll"] - rows["B"]["done"]["curve"][-1]["nll"]
    selected = "B" if gain >= plan["required_nll_gain"] else "A"
    write_json(args.output, {"rows": rows, "grid": grid, "gain": gain, "selected": selected})


if __name__ == "__main__":
    main()
