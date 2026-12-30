"""Continue the E552 conditions to 16M and compare two fixed seeds."""

import argparse
import json
import math
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import artifacts, read
from experiments.E552.run import plan_and_config
from lowbit_learning.lm.runner import execute


ROOT = Path(__file__).resolve().parents[2]


def conditions(plan):
    return [(method, seed, rate) for method, rate in plan["rates"].items() for seed in plan["seeds"]]


def result(runs, plan, method, seed, rate, stage="main"):
    prior = plan["reuse"].get(f"{method}/{seed}") if stage == "main" else None
    if prior:
        path = runs / "E548" / prior
        data = read(path / "done.json")
        config = read(path / "config.json")["training_identity"]
        expected = (method, seed, rate, plan["dataset_sha256"], plan["gpu"], str(torch.__version__), torch.version.cuda)
        actual = tuple(config[key] for key in ("method", "seed", "rate", "dataset_sha256")) + tuple(
            config["environment"][key] for key in ("gpu", "torch", "cuda"))
        if actual != expected or data["tokens"] < plan["main_tokens"]:
            raise ValueError(f"Historical run differs from the E554 comparison: {path}")
        return data, None
    return artifacts(runs, plan, stage, method, seed, rate, "E554")


def gate(plan, rows, earlier, later):
    scores = {}
    for seed in plan["seeds"]:
        cohort = {row["method"]: row for row in rows if row["seed"] == seed}
        ref, candidate = (cohort[key] for key in ("R0", "D-counter-rms"))
        if "failed" in ref or "failed" in candidate:
            scores[str(seed)] = {"judgment": "failed"}
            continue
        positions = lambda row: [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in row["curve"]]
        for other in cohort.values():
            if "failed" not in other and positions(other) != positions(ref):
                raise ValueError("Conditions differ in evaluation steps or token positions")
        a, b = [next(p for p in ref["curve"] if p["tokens"] >= t) for t in (earlier, later)]
        c, d = [next(p for p in candidate["curve"] if p["tokens"] >= t) for t in (earlier, later)]
        gap_before, gap_after = c["nll"] - a["nll"], d["nll"] - b["nll"]
        stable = d["nll"] < c["nll"]
        respective = plan["gate"]["support_ppl_ratio"], plan["gate"]["continue_ppl_ratio"]
        judgment = "not-eligible"
        if stable and gap_after <= math.log(respective[0]):
            judgment = "support"
        elif stable and gap_after <= math.log(respective[1]) and gap_after < gap_before:
            judgment = "provisional"
        scores[str(seed)] = {"judgment": judgment, "prior_nll_gap": gap_before, "final_nll_gap": gap_after,
                             "final_ppl_ratio": math.exp(gap_after)}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("main", "extend", "gate", "extended-gate"), required=True)
    args = parser.parse_args()
    plan = read(ROOT / "configs/experiments/E554.json")
    _, config, _ = plan_and_config()
    config["budget"].update(main_tokens=plan["main_tokens"], diagnosis_tokens=plan["extended_tokens"])
    config["phase13"] = plan
    if torch.cuda.get_device_name() != plan["gpu"]:
        raise ValueError("The runtime GPU differs from the planned GPU")
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset manifest differs from the experiment plan")
    runs = args.drive / "runs"
    run_stage = "diagnosis" if args.stage in ("extend", "extended-gate") else "main"
    if run_stage == "diagnosis":
        config["train"]["validation_tokens"].extend([24000000, plan["extended_tokens"]])
    rows = []
    for method, seed, rate in conditions(plan):
        if run_stage == "diagnosis" and method == "R1":
            continue
        data, resume = result(runs, plan, method, seed, rate, run_stage)
        if data is None and args.stage in ("main", "extend"):
            if resume is None and args.stage == "main":
                source = plan["resume"].get(f"{method}/{seed}")
                if source:
                    resume = Path(read(runs / "E552" / source / "done.json")["final_checkpoint"])
            if resume is None and args.stage == "extend":
                previous, _ = result(runs, plan, method, seed, rate)
                if previous is None or "failed" in previous:
                    raise ValueError(f"No final checkpoint to extend: {method}/{seed}")
                resume = Path(previous["final_checkpoint"])
            try:
                torch.cuda.empty_cache()
                path = execute(config, "E554", dataset, runs, method, seed, rate, run_stage, "cuda", resume)
                data = read(path / "done.json")
            except FloatingPointError as failure:
                print(f"{method}/{seed} failed: {failure}", flush=True)
                continue
        if data is None:
            raise ValueError(f"Missing {method}/{seed} at {run_stage}")
        rows.append({"method": method, "seed": seed, "rate": rate, **data})
    if args.stage in ("gate", "extended-gate"):
        earlier, later = (plan["main_tokens"], plan["extended_tokens"]) if run_stage == "diagnosis" else (
            plan["main_tokens"] // 2, plan["main_tokens"])
        scores = gate(plan, rows, earlier, later)
        judgments = {r["judgment"] for r in scores.values()}
        action = "stop" if not judgments <= {"support", "provisional"} else (
            "extend" if "provisional" in judgments and run_stage == "main" else "E555")
        print(json.dumps({"per_seed": scores, "action": action, "conditions": rows}, allow_nan=False))


if __name__ == "__main__":
    main()
