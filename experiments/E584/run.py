"""Confirm finite-state training with reduced-precision microbatch storage."""

import argparse
import math
import os
from pathlib import Path

import torch

from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E574.run import verify_state
from experiments.E580.run import aligned, configuration, launch_case, record
from lowbit_learning.lm.finite_accumulator import FiniteAccumulation, FiniteOrdinary
from lowbit_learning.lm.runner import write_json


def setup_deterministic(enabled):
    if enabled:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(enabled)
    torch.backends.cuda.enable_cudnn_sdp(not enabled)
    torch.backends.cuda.enable_flash_sdp(not enabled)
    torch.backends.cuda.enable_mem_efficient_sdp(not enabled)
    torch.backends.cuda.enable_math_sdp(True)


def run_case(args, plan, rule, vector, mode, updates, *, stage="smoke", diagnostic=False, resume=None):
    experiment = "E584"
    args.stage, args.device = stage, "cuda"
    source, config = configuration(experiment, mode, plan["updates"], plan["seed"])
    config["phase19"].update(rule=rule, vector=vector, profile=diagnostic, smoke_updates=updates)
    config["budget"]["smoke_updates"] = updates
    if resume is not None:
        config["phase19"]["resume_source"] = str(resume)
    if torch.are_deterministic_algorithms_enabled():
        config["train"]["deterministic_replay"] = True
    if mode == "BF16":
        config["train"]["accumulation_dtype"] = "bfloat16"
    learner_holder = []

    def factory(*values, **options):
        kwargs = dict(rule=rule, vector_rate=.0003 if vector == "B" else None,
                      warmup=config["train"]["warmup_updates"], samples=[1,8,16,32] if diagnostic else [])
        if mode == "ordinary":
            learner = FiniteOrdinary(*values, **kwargs, **options)
        else:
            learner = FiniteAccumulation(*values, accumulation_dtype=torch.bfloat16 if mode == "BF16" else torch.float32,
                                         **kwargs, **options)
        learner_holder.append(learner)
        return learner

    folder = launch_case(args, experiment, source, config, "D-counter-rms",
                         plan["seed"], plan["rate"], factory, initial_resume=resume)
    results = record(folder)
    if learner_holder and diagnostic:
        learner = learner_holder[0]
        write_json(folder / "memory-profile.json", {"trace": learner.trace,
            "gradient_samples": learner.gradient_trace, "sample_error": getattr(learner, "sample_error", {})})
    if diagnostic:
        results["profile"] = read(folder / "memory-profile.json")
    return results


def check_equal(a, b):
    result = verify_state(a, b)
    if any(not val for key, val in result.items() if key != "nll_difference") or result["nll_difference"] != 0.:
        raise ValueError(f"FP32 comparison failed: {result}")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--confirmation", type=Path, required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E584.json")
    selection, confirmation = read(args.selection), read(args.confirmation)
    arm = selection["selected"]
    if not arm or not confirmation["eight_million_confirmed"]:
        write_json(args.output, {"finished": True, "tested": False, "reason": "No independently confirmed E582 candidate"})
        return
    rule = read(ROOT / "configs/experiments/E582.json")["rules"][arm]
    vector = selection["vector_condition"]
    setup_deterministic(True)
    ordinary = run_case(args, plan, rule, vector, "ordinary", plan["smoke_updates"], diagnostic=True)
    f32 = run_case(args, plan, rule, vector, "separated-f32", plan["smoke_updates"], diagnostic=True)
    equivalence = check_equal(ordinary, f32)
    gradient_samples_match = ordinary["profile"]["gradient_samples"] == f32["profile"]["gradient_samples"]
    if not gradient_samples_match:
        raise ValueError("Sampled gradients differ in FP32 separated accumulation")
    prefix = run_case(args, plan, rule, vector, "separated-f32", plan["resume_prefix"])
    resumed = run_case(args, plan, rule, vector, "separated-f32", plan["smoke_updates"]-plan["resume_prefix"],
                       resume=Path(prefix["done"]["final_checkpoint"]))
    replay = check_equal(f32, resumed)
    setup_deterministic(False)
    details = {mode: run_case(args, plan, rule, vector, mode, plan["smoke_updates"], diagnostic=True)
               for mode in ("ordinary","BF16")}
    result = {"tested": True, "rule": rule, "vector": vector, "details": details, "fp32_equivalence": equivalence,
              "fp32_gradient_samples_match": gradient_samples_match, "fp32_resume_equivalence": replay}
    write_json(args.output, result)
    runs = {mode: run_case(args, plan, rule, vector, mode, plan["smoke_updates"], stage="main")
            for mode in ("ordinary","BF16")}
    aligned(list(runs.values()))
    original, bf16 = runs.values()
    delta = bf16["done"]["curve"][-1]["nll"] - original["done"]["curve"][-1]["nll"]
    peak = lambda row: row["progress"]["training_memory_peaks"]["peak_allocated_bytes"]
    saved = peak(original) - peak(bf16)
    result.update(finished=True, runs=runs, delta_nll=delta, peak_reduction_bytes=saved,
                  qualifies=delta <= math.log(plan["maximum_ppl_ratio"]) and saved > 0)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
