"""Confirm eligible Phase 18 candidates before running the single integrated condition."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E576.run import compare, config_for
from experiments.E578.run import run_case
from lowbit_learning.lm.runner import execute, write_json


def pulse_case(args, arm, seed, target_steps):
    _, _, source, config, method, rate = config_for(arm)
    train = config["train"]
    max_inputs = target_steps * train["batch_sequences"] * config["model"]["context"]
    config["budget"].update(main_updates=target_steps, main_tokens=max_inputs + 1)
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != source["dataset_sha256"]:
        raise ValueError("Wrong dataset")
    torch.cuda.empty_cache()
    folder = execute(config, "E579", dataset, args.drive / "runs", method, seed, rate, "main", "cuda")
    done = read(folder / "done.json")
    if done["step"] != target_steps:
        raise ValueError("Independent condition did not reach the 8M target")
    return {"run": str(folder), "done": done, "config": read(folder / "config.json"),
            "progress": read(folder / "progress.json")}


def matched_final(*results):
    points = [row["done"]["curve"][-1] for row in results]
    keys = ("step", "tokens", "evaluation_tokens", "compute")
    if any([p[key] for key in keys] != [points[0][key] for key in keys] for p in points[1:]):
        raise ValueError("Final evaluations must share the compute and presentation budget")
    return [p["nll"] for p in points]


def compare_memory(reference, candidate, plan, memory_plan):
    a, b = matched_final(reference, candidate)
    before, after = (row["peak_allocated_bytes"] for row in (reference, candidate))
    mib = (before - after) / 2**20
    fraction = (before - after) / before
    threshold_pass = (mib >= memory_plan["minimum_peak_reduction_mib"]
                      or fraction >= memory_plan["minimum_peak_reduction_fraction"])
    return {"ppl_ratio": math.exp(b - a), "delta_nll": b - a,
            "peak_reduction_mib": mib, "peak_reduction_fraction": fraction,
            "passes": b - a <= math.log(plan["accumulation_max_ppl_ratio"]) and threshold_pass}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--pulse-b", type=Path, required=True)
    cli.add_argument("--pulse-c", type=Path, required=True)
    cli.add_argument("--accumulation", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E579.json")
    memory_plan = read(ROOT / "configs/experiments/E578.json")
    pulse = {arm: read(path) for arm, path in (("B", args.pulse_b), ("C", args.pulse_c))}
    target = pulse["B"]["differences"][-1]
    if pulse["C"]["differences"][-1]["compute"] != target["compute"]:
        raise ValueError("The E576 arms disagree on the confirmation compute budget")
    updates = target["step"]
    improvements = {arm: run["differences"][-1]["gain"] for arm, run in pulse.items() if run["qualifies"]}
    arm = max(improvements, key=improvements.get) if improvements else None
    acc = read(args.accumulation)
    accumulator = acc.get("selected", "bf16") if acc["qualifies"] else None
    results = {"selected_pulse": arm, "selected_accumulator": accumulator,
               "pulse_improvements": improvements, "accumulation_source": str(args.accumulation),
               "target_compute": target["compute"], "target_updates": updates}
    write_json(args.output, results)
    if arm:
        control = pulse_case(args, "A", plan["independent_seed"], updates)
        candidate = pulse_case(args, arm, plan["independent_seed"], updates)
        if candidate["done"]["compute"] != target["compute"]:
            raise ValueError("The independent seed changed cumulative input compute")
        differences = compare(candidate, control)
        results["pulse"] = {"reference": control, "candidate": candidate, "differences": differences,
                            "passes": differences[-1]["gain"] >= plan["pulse_nll_gain"]}
        write_json(args.output, results)
    if accumulator:
        lower_precision = SimpleNamespace(drive=args.drive, cache=args.cache, seed=plan["quality_seed"],
                                          stage="main", experiment="E579")
        control = run_case(lower_precision, memory_plan, "paired", instrument=False, main_updates=updates)
        candidate = run_case(lower_precision, memory_plan, accumulator, instrument=False, main_updates=updates)
        if candidate["done"]["compute"] != target["compute"]:
            raise ValueError("The memory experiment changed cumulative input compute")
        results["accumulation"] = {"reference": control, "candidate": candidate,
                                   **compare_memory(control, candidate, plan, memory_plan)}
        write_json(args.output, results)
        if results.get("pulse", {}).get("passes") and results["accumulation"]["passes"]:
            pulse_parameters = pulse[arm]["config"]["training_identity"]["matrix_pulse"]
            combined = run_case(lower_precision, memory_plan, accumulator, instrument=False,
                                matrix_pulse=pulse_parameters, main_updates=updates)
            compare_to_p15 = compare_memory(control, combined, plan, memory_plan)
            bf_only, mixed = matched_final(candidate, combined)
            results["integrated"] = {"candidate": combined, "versus_p15": compare_to_p15,
                                     "gain_over_accumulation_alone": bf_only - mixed}
    results["finished"] = True
    write_json(args.output, results)


if __name__ == "__main__":
    main()
