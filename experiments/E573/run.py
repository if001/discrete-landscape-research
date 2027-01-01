"""Confirm the selected fixed-point transition against matching E572 scale baselines."""

import argparse
import math
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E572.run import setup
from lowbit_learning.lm.runner import execute, write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--e571", type=Path, required=True)
    cli.add_argument("--e572", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    selection = read(args.e571)
    if not selection["advance_e573"]:
        write_json(args.output, {"tested": False, "reason": "E571 did not pass"})
        return
    prior = read(args.e572)
    plan = read(ROOT / "configs/experiments/E573.json")
    seed, budget = prior["seed"], prior["budget"]
    base_plan, source, cfg, method, rate = setup("P15", budget)
    if seed != plan["minimum_seed"] or budget not in base_plan["budgets"]:
        raise ValueError("Unmatched E572 seed or budget")
    cfg["phase17_candidate"] = plan
    cfg["train"]["matrix_residual"] = plan["method"]
    data = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
    if data.name != source["dataset_sha256"]:
        raise ValueError("Wrong dataset manifest")
    runs = args.drive / "runs"
    completed, resume, best = None, None, -1
    for h in sorted((runs / "E573").glob(f"*-main-*-{seed}-*/config.json"), reverse=True):
        if read(h)["config"].get("phase17_candidate") != plan:
            continue
        if (h.parent / "done.json").is_file():
            final = read(h.parent / "done.json")
            if budget <= final["tokens"] < budget + 6144:
                completed = h.parent
                break
        if (h.parent / "progress.json").is_file():
            progress = read(h.parent / "progress.json")
            path = progress["last_checkpoint"]
            if path and Path(path).is_file() and best < progress["tokens"] < budget:
                resume, best = Path(path), progress["tokens"]
    if completed is None:
        completed = execute(cfg, "E573", data, runs, method, seed, rate, "main", "cuda", resume)
    done = read(completed / "done.json")
    r0, p15 = (prior["rows"][arm]["done"]["curve"][-1] for arm in ("R0", "P15"))
    point = done["curve"][-1]
    keys = ("tokens", "evaluation_tokens", "step")
    match = lambda p: tuple(p[k] for k in keys)
    if not match(point) == match(r0) == match(p15):
        raise ValueError("The quality evaluation positions differ")
    progress = read(completed / "progress.json")
    write_json(args.output, {"tested": True, "run": str(completed), "result": done, "progress": progress,
        "r0": r0, "p15": p15, "ppl_ratio_to_p15": math.exp(point["nll"] - p15["nll"]),
        "ppl_ratio_to_r0": math.exp(point["nll"] - r0["nll"])})


if __name__ == "__main__":
    main()
