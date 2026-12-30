"""Continue the E553 artificial tasks and evaluate fixed intervention pairs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.E525.verify import pair_following
from experiments.E533.run import dataset_set, parser, run
from experiments.E542.run import settings
from experiments.E545.run import precision_config
from experiments.E546.reserve import make_pairs
from experiments.E553.run import AdaptiveCounter


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sources(runs, plan):
    results = {}
    for file in (runs / "E553").glob("*/summary.json"):
        row = read(file)
        if row["step"] == plan["resume_step"] and row["failure"] is None:
            key = (row["task"], row["method"], row["seed"], row["lr"])
            if key in results:
                raise ValueError(f"Ambiguous E553 checkpoint for {key}")
            results[key] = file.parent
    return results


def restore(path, args, config, plan):
    saved = read(path / "config.json")
    prior = saved["arguments"]
    for key in ("learning", "ref", "plan", "calibration_bounds"):
        if saved[key] != config[key]:
            raise ValueError(f"Resume setting differs: {key}")
    if args.method == "D-counter-rms" and saved["counter_study"]["methods"] != config["counter_study"]["methods"]:
        raise ValueError("Adaptive update settings differ")
    for key in ("method", "task", "seed", "rate", "batch"):
        if prior[key] != getattr(args, key):
            raise ValueError(f"Resume argument differs: {key}")
    state = torch.load(path / "checkpoint.pt", weights_only=False, map_location="cpu")
    record = read(path / "summary.json")
    if state["step"] != record["step"] or state["step"] != plan["resume_step"]:
        raise ValueError("Unexpected checkpoint step")
    return state | {"validation_nll": record["curve"][-1]["nll"], "validation_atol": plan["validation_atol"]}


def fixed_pair_probe(task, cfg, plan):
    sets, tags = dataset_set(task, cfg["learning"], cfg["ref"])
    occupied = {tuple(row) for values in sets.values() for row in values.tolist()}
    pairs = make_pairs(task, sets["validation"].numpy(), tags["validation"],
                       plan["pairs"], occupied, plan["pair_seed"])
    digest = hashlib.sha256()
    for before, after, position in pairs:
        digest.update(np.asarray([before, after], dtype="<i8").tobytes())
        digest.update(position.to_bytes(4, "little"))
    pair_sha = digest.hexdigest()

    def probe(model):
        bounds = (4, 8) if task == "D3" else (0, 8)
        scores = pair_following(model.logits, pairs, bounds, cfg["learning"]["batch_size"])
        return {"pairs": {k: v for k, v in scores.items() if k != "cases"} | {"sha256": pair_sha}}

    return probe


def train(plan, command):
    cli = parser("E556")
    cli.add_argument("--resume-run")
    args = cli.parse_args(command)
    cfg = precision_config(settings("E553"), 4)
    args.interval = plan["validation_interval"]
    cfg["phase14"] = plan
    resume = restore(Path(args.resume_run), args, cfg, plan) if args.resume_run else None
    run(args, {"D-counter-rms": AdaptiveCounter}, cfg, resume=resume, validation_probe=fixed_pair_probe(args.task, cfg, plan))


def cases(plan):
    return [(task, method, seed, rate) for task in plan["tasks"] for method, rates in plan["rates"].items()
            for rate in rates for seed in plan["seeds"]]


def sweep(plan, command):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", required=True, type=Path)
    cli.add_argument("--stage", choices=("smoke", "main", "summary"), required=True)
    args = cli.parse_args(command)
    if args.stage == "smoke":
        for task in plan["tasks"]:
            train(plan, ["--task", task, "--method", "D-counter-rms", "--seed", "556100",
                         "--rate", "0.05", "--steps", "8", "--output-root", str(args.runs)])
        return
    saved = {}
    for file in sorted((args.runs / "E556").glob("*/summary.json")):
        row = read(file)
        if row["step"] == plan["train_steps"] and row["failure"] is None and (file.parent / "checkpoint.pt").is_file():
            saved[row["task"], row["method"], row["seed"], row["lr"]] = row | {"run_id": file.parent.name}
    if args.stage == "summary":
        rows = [saved[key] for key in cases(plan)]
        for task in plan["tasks"]:
            digests = {p["pairs"]["sha256"] for row in rows if row["task"] == task for p in row["curve"]}
            if len(digests) != 1:
                raise ValueError("Intervention pair sets differ within a task")
        print(json.dumps(rows, allow_nan=False))
        return
    prior = sources(args.runs, plan)
    for task, method, seed, rate in cases(plan):
        key = task, method, seed, rate
        if key in saved:
            continue
        argv = [sys.executable, "-m", "experiments.E556.run", "train", "--task", task, "--method", method,
                "--seed", str(seed), "--rate", str(rate), "--steps", str(plan["train_steps"]),
                "--output-root", str(args.runs)]
        if method != "D-counter-rms" or rate != 0.05:
            argv.extend(["--resume-run", str(prior[key])])
        subprocess.run(argv, check=True, cwd=ROOT, env=os.environ | {"PYTHONPATH": str(ROOT / "src")})


if __name__ == "__main__":
    settings_file = read(ROOT / "configs/experiments/E556.json")
    if sys.argv[1:2] == ["train"]:
        train(settings_file, sys.argv[2:])
    else:
        sweep(settings_file, sys.argv[1:])
