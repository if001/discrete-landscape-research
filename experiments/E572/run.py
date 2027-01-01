"""Measure the baseline quality gap at 97.6M, independently of E570 selection."""

import argparse
import math
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import METHOD, ROOT, config_for
from lowbit_learning.lm.runner import execute, write_json


def setup(arm, budget):
    plan = read(ROOT / "configs/experiments/E572.json")
    source, cfg = config_for("D8-wide")
    cfg["model"] = plan["model"]
    cfg["budget"].update(main_tokens=budget, smoke_updates=plan["smoke_updates"])
    cfg["phase17_scale"] = {"plan": plan, "arm": arm}
    if arm == "P15":
        cfg["train"]["matrix_width_switch"] = {
            "start_tokens": plan["budgets"][0], "new_width": 4, "new_strength": .2}
        method, rate = METHOD, .05
    elif arm == "R0":
        cfg["train"].pop("matrix_pulse")
        cfg["train"]["finer_matrix_grid"] = False
        method, rate = "R0", .0003
    else:
        raise ValueError(arm)
    return plan, source, cfg, method, rate


def matched_runs(runs, plan, arm, seed, stage):
    for path in sorted((runs / "E572").glob(f"*-{stage}-*-{seed}-*/config.json"), reverse=True):
        cfg = read(path)
        if cfg["config"].get("phase17_scale") == {"plan": plan, "arm": arm}:
            if cfg["parameters"] != plan["expected_parameters"]:
                raise ValueError("The model size differs from E569")
            yield path.parent


def run_for(drive, cache, arm, seed, stage, budget):
    plan, source, cfg, method, rate = setup(arm, budget)
    runs = drive / "runs"
    resume, available = None, -1
    for folder in matched_runs(runs, plan, arm, seed, stage):
        if (folder / "done.json").is_file():
            state = read(folder / "done.json")
            if stage == "smoke" or budget <= state["tokens"] < budget + 6144:
                return folder
        if stage == "main" and (folder / "progress.json").is_file():
            state = read(folder / "progress.json")
            path = state["last_checkpoint"]
            if path and Path(path).is_file() and available < state["tokens"] < budget:
                resume, available = Path(path), state["tokens"]
    data = stage_data(drive / "data" / cfg["data"]["version"], cache)
    if data.name != source["dataset_sha256"]:
        raise ValueError("Wrong dataset manifest")
    torch.cuda.empty_cache()
    print(f"E572 {arm} {seed} {stage} {budget}", flush=True)
    return execute(cfg, "E572", data, runs, method, seed, rate, stage, "cuda", resume)


def summary(runs, plan, seed, budget):
    rows = {}
    for arm in ("R0", "P15"):
        for folder in matched_runs(runs, plan, arm, seed, "main"):
            if not (folder / "done.json").is_file():
                continue
            done = read(folder / "done.json")
            if budget <= done["tokens"] < budget + 6144:
                switch = folder / "matrix-width-switch.json"
                rows[arm] = {"run": str(folder), "done": done, "config": read(folder / "config.json"),
                             "progress": read(folder / "progress.json"),
                             "switch": read(switch) if switch.is_file() else None}
                break
    if set(rows) != {"R0", "P15"}:
        raise ValueError("Expected a matched pair of E572 results")
    sources = plan["references_16m"][str(seed)]
    curve = lambda arm: rows[arm]["done"]["curve"]
    refs = {arm: read(runs / file / "done.json")["curve"] for arm, file in sources.items()}
    keys = ("step", "tokens", "evaluation_tokens")
    validate = lambda x: [tuple(p[k] for k in keys) for p in x]
    if validate(curve("R0")) != validate(curve("P15")):
        raise ValueError("97.6M evaluation positions differ")
    gaps = []
    for p, a in zip(curve("P15"), curve("R0"), strict=True):
        small = {arm: next(x for x in arr if x["tokens"] == p["tokens"]) for arm, arr in refs.items()}
        if any(v["evaluation_tokens"] != p["evaluation_tokens"] for v in small.values()):
            raise ValueError("16.9M evaluation budget differs")
        gap = p["nll"] - a["nll"]
        small_gap = small["P15"]["nll"] - small["R0"]["nll"]
        gaps.append({"tokens": p["tokens"], "step": p["step"], "scale_gap": gap,
                     "scale_ratio": math.exp(gap), "small_gap": small_gap, "small_ratio": math.exp(small_gap),
                     "reduction": 1-gap/small_gap if small_gap > 0 else None})
    return {"seed": seed, "budget": budget, "rows": rows, "gaps": gaps}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--stage", choices=("smoke", "main", "summary", "confirm"), required=True)
    cli.add_argument("--tokens", type=int, choices=(8000000, 16000000), default=8000000)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    plan, _, _, _, _ = setup("P15", args.tokens)
    runs = args.drive / "runs"
    if args.stage == "summary":
        write_json(args.output, summary(runs, plan, plan["seed"], args.tokens))
        return
    if args.stage == "confirm":
        base = summary(runs, plan, plan["seed"], plan["budgets"][-1])
        comparisons = base["gaps"][-2:]
        final = comparisons[-1]["reduction"]
        earlier = comparisons[0]["reduction"]
        qualifies = final is not None and earlier is not None and final >= plan["relative_gap_reduction_for_confirmation"] and earlier > 0
        result = {"qualifies": qualifies, "seed": plan["confirmation_seed"], "criteria_comparisons": comparisons}
        if qualifies:
            for budget in plan["budgets"]:
                for arm in ("R0", "P15"):
                    run_for(args.drive, args.cache, arm, plan["confirmation_seed"], "main", budget)
            result["confirmation"] = summary(runs, plan, plan["confirmation_seed"], plan["budgets"][-1])
        write_json(args.output, result)
        return
    for arm in ("R0", "P15"):
        run_for(args.drive, args.cache, arm, plan["seed"], args.stage, args.tokens)


if __name__ == "__main__":
    main()
