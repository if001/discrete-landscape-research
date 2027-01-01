"""Conditionally test fine residuals without changing matrix scales or pulse width."""

import argparse
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import METHOD, ROOT
from experiments.E570.run import settings
from lowbit_learning.lm.runner import execute, write_json


def run_for(args, plan, arm, seed, budget, *, smoke=False, source_checkpoint=None):
    runs = args.drive / "runs"
    _, cfg, src = settings("A1")
    cfg.pop("phase17")
    cfg["phase17_residual"] = {"plan": plan, "arm": arm}
    cfg["budget"].update(main_tokens=budget, smoke_updates=plan["smoke_updates"])
    if arm != "P15":
        cfg["train"]["matrix_residual"] = arm
    if budget > plan["budgets"][0]:
        cfg["train"]["matrix_width_switch"] = {"start_tokens": plan["budgets"][0], "new_width": 4, "new_strength": .2}
    stage = "smoke" if smoke else "main"
    resume, last_tokens = source_checkpoint, -1
    for f in sorted((runs / "E571").glob(f"*-{stage}-*-{seed}-*/config.json"), reverse=True):
        if read(f)["config"]["phase17_residual"] != cfg["phase17_residual"]:
            continue
        folder = f.parent
        if (folder / "done.json").is_file():
            row = read(folder / "done.json")
            if smoke or budget <= row["tokens"] < budget + 6144:
                return folder
        if not smoke and (folder / "progress.json").is_file():
            row = read(folder / "progress.json")
            if row["last_checkpoint"] and last_tokens < row["tokens"] < budget:
                path = Path(row["last_checkpoint"])
                if path.is_file():
                    resume, last_tokens = path, row["tokens"]
    data = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
    if data.name != src["dataset_sha256"]:
        raise ValueError("Wrong dataset manifest")
    torch.cuda.empty_cache()
    print(f"E571 {arm} {seed} {stage} {budget}", flush=True)
    return execute(cfg, "E571", data, runs, METHOD, seed, .05, stage, "cuda", resume)


def result(folder):
    return {"run": str(folder), "done": read(folder / "done.json"),
            "progress": read(folder / "progress.json"),
            "switch": read(folder / "matrix-width-switch.json") if (folder / "matrix-width-switch.json").exists() else None}


def aligned(candidate, reference):
    keys = ("tokens", "step", "evaluation_tokens")
    last = lambda row: tuple(row["done"]["curve"][-1][k] for k in keys)
    if last(candidate) != last(reference):
        raise ValueError("Evaluation points do not match")


def capacity(row):
    return sum(x["actual_bytes"] for x in row["done"]["capacity"].values())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--e570", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E571.json")
    selection = read(args.e570)
    if not selection["advance_e571"]:
        write_json(args.output, {"tested": False, "reason": "E570 did not pass", "advance_e573": False})
        return
    seed = plan["seeds"][0]
    budget, continuation = plan["budgets"]
    arms = ("F32-residual", "Q-residual")
    main = {"P15": result(Path(selection["rows"]["A1"]["run"]))}
    for arm in arms:
        run_for(args, plan, arm, seed, budget, smoke=True)
        main[arm] = result(run_for(args, plan, arm, seed, budget))
        aligned(main[arm], main["P15"])
    p15, trial = (main[k] for k in ("P15", "Q-residual"))
    p15_nll = p15["done"]["curve"][-1]["nll"]
    curve = trial["done"]["curve"]
    peak = lambda row: row["progress"]["training_memory_peaks"]["peak_allocated_bytes"]
    first_gate = (p15_nll - curve[-1]["nll"] >= plan["minimum_gain"]
                  and curve[-1]["nll"] <= curve[-2]["nll"]
                  and capacity(trial) <= capacity(p15)
                  and peak(trial) <= plan["max_peak_allocated_ratio"] * peak(p15))
    out = {"tested": True, "main": main, "continue": first_gate, "advance_e573": False}
    # Preserve the 8M comparison even if a later continuation is interrupted.
    write_json(args.output.with_name(args.output.stem + "-8M.json"), out)
    if first_gate:
        scores = {}
        for current_seed in plan["seeds"]:
            pair = {}
            for arm in ("P15", "Q-residual"):
                checkpoint = Path(main[arm]["done"]["final_checkpoint"]) if current_seed == seed else None
                pair[arm] = result(run_for(args, plan, arm, current_seed, continuation, source_checkpoint=checkpoint))
            aligned(pair["Q-residual"], pair["P15"])
            adam_folder = args.drive / "runs" / plan["reference_adamw"][str(current_seed)]
            adam = result(adam_folder)
            aligned(pair["P15"], adam)
            base, new, ref = (r["done"]["curve"][-1] for r in (pair["P15"], pair["Q-residual"], adam))
            gap = base["nll"] - ref["nll"]
            scores[current_seed] = {"rows": pair, "adamw": ref,
                "stable": new["nll"] <= pair["Q-residual"]["done"]["curve"][-2]["nll"],
                "ppl_improvement": 1-new["ppl"]/base["ppl"],
                "gap_closure": (base["nll"]-new["nll"])/gap if gap > 0 else None}
        out["confirmation"] = scores
        out["advance_e573"] = all(s["stable"] for s in scores.values()) and (
            all(s["ppl_improvement"] >= plan["minimum_ppl_improvement"] for s in scores.values())
            or all(s["gap_closure"] is not None and s["gap_closure"] >= plan["minimum_gap_closure"] for s in scores.values()))
    write_json(args.output, out)


if __name__ == "__main__":
    main()
