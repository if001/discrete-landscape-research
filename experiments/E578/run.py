"""Compare reduced precision gradient storage to matched ordinary accumulation."""

import argparse
import math
import os
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E572.run import setup
from experiments.E574.run import verify_state
from lowbit_learning.lm.gradient_accumulator import AccumulatingLearner
from lowbit_learning.lm.memory_profile import ProfiledLearner
from lowbit_learning.lm.runner import execute, write_json


def run_case(args, plan, mode, *, updates=None, resume=None, instrument=True, matrix_pulse=None, main_updates=None):
    base, source, config, method, rate = setup("P15", 8000000)
    train = config["train"]
    if matrix_pulse is not None:
        train["matrix_pulse"].update(matrix_pulse)
        train.pop("matrix_width_switch")
    train.update(compute_accounting=True, memory_profile=f"phase18-{mode}")
    if args.stage == "verify":
        train["deterministic_replay"] = True
    config["budget"]["smoke_updates"] = plan["updates"] if updates is None else updates
    if main_updates is not None:
        max_inputs = main_updates * train["batch_sequences"] * config["model"]["context"]
        config["budget"].update(main_updates=main_updates, main_tokens=max_inputs + 1)
    if mode == "bf16":
        train["accumulation_dtype"] = "bfloat16"
    samples = plan["samples"] if instrument else []
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != source["dataset_sha256"]:
        raise ValueError("Wrong dataset")
    holder = []

    def factory(*values, **options):
        if mode == "paired":
            learner = ProfiledLearner(*values, profiling_mode="paired", samples=samples, **options)
        else:
            dtype = torch.bfloat16 if mode == "bf16" else torch.float32
            learner = AccumulatingLearner(*values, accumulation_dtype=dtype, samples=samples, **options)
        holder.append(learner)
        return learner

    torch.cuda.empty_cache()
    run = execute(config, args.experiment, dataset, args.drive / "runs", method, args.seed, rate,
                  "main" if args.stage == "main" else "smoke", "cuda", resume, learner_factory=factory)
    learner = holder[0]
    profile = {"trace": learner.trace, "gradient_samples": learner.gradient_trace,
               "sample_error": getattr(learner, "sample_error", {})}
    if learner.parameters != base["expected_parameters"]:
        raise ValueError("Wrong model size")
    if instrument:
        write_json(run / "memory-profile.json", profile)
    progress = read(run / "progress.json")
    peak = progress["training_memory_peaks"]["peak_allocated_bytes"]
    reserved = progress["training_memory_peaks"]["peak_reserved_bytes"]
    if profile["trace"]:
        peak = max(peak, *(row["preceding_interval_peak_allocated"] for row in profile["trace"]))
        reserved = max(reserved, *(row["preceding_interval_peak_reserved"] for row in profile["trace"]))
    return {"run": str(run), "done": read(run / "done.json"), "progress": progress, "profile": profile,
            "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved}


def same_state(ordinary, actual):
    evidence = verify_state(ordinary, actual)
    passed = evidence["nll_difference"] == 0 and all(
        valid for key, valid in evidence.items() if key != "nll_difference")
    return evidence | {"passed": passed}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--stage", choices=("verify", "smoke", "main"), required=True)
    cli.add_argument("--arm", choices=("paired", "bf16"))
    cli.add_argument("--seed", type=int, default=5480)
    cli.add_argument("--experiment", default="E578", choices=("E578", "E579"))
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E578.json")
    if args.stage == "verify":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        paired = run_case(args, plan, "paired")
        f32 = run_case(args, plan, "f32")
        prefix = run_case(args, plan, "f32", updates=plan["resume_prefix_updates"], instrument=False)
        resumed = run_case(args, plan, "f32", updates=plan["updates"] - plan["resume_prefix_updates"],
                           resume=Path(prefix["done"]["final_checkpoint"]), instrument=False)
        comparisons = {"paired_to_f32": same_state(paired, f32), "f32_replay": same_state(f32, resumed)}
        gradient_match = paired["profile"]["gradient_samples"] == f32["profile"]["gradient_samples"]
        write_json(args.output, {"comparisons": comparisons, "matched_gradient_samples": gradient_match,
                                 "ordinary": paired, "f32": f32,
                                 "prefix": prefix, "resumed": resumed})
        if not gradient_match or not all(item["passed"] for item in comparisons.values()):
            raise ValueError("FP32 separated accumulation did not exactly reproduce ordinary accumulation")
    elif args.stage == "smoke":
        paired = run_case(args, plan, "paired")
        bf16 = run_case(args, plan, "bf16")
        plain_paired = run_case(args, plan, "paired", instrument=False)
        plain_bf16 = run_case(args, plan, "bf16", instrument=False)
        before, after = (row["peak_allocated_bytes"] for row in (plain_paired, plain_bf16))
        reduction = (before - after) / 2**20
        frac = (before - after) / before
        samples = bf16["profile"]["sample_error"]
        cosines = [row["cosine"] for step in samples.values() for row in step.values()
                   if row["cosine"] is not None]
        pooled_cosine = {}
        for step, tensors in samples.items():
            dots = sum(row["dot"] for row in tensors.values())
            norm_product = math.sqrt(sum(row["reference_l2"]**2 for row in tensors.values())
                                     * sum(row["actual_l2"]**2 for row in tensors.values()))
            pooled_cosine[step] = min(1., max(-1., dots / norm_product)) if norm_product else None
        valid_pooled = [value for value in pooled_cosine.values() if value is not None]
        qualifying = ((reduction >= plan["minimum_peak_reduction_mib"] or frac >= plan["minimum_peak_reduction_fraction"])
                      and bool(valid_pooled) and min(valid_pooled) >= plan["minimum_sample_cosine"])
        write_json(args.output, {"paired": paired, "bf16": bf16, "plain_paired": plain_paired,
                                 "plain_bf16": plain_bf16, "peak_reduction_mib": reduction,
                                 "peak_reduction_fraction": frac, "min_tensor_cosine": min(cosines, default=None),
                                 "pooled_cosine": pooled_cosine,
                                 "low_tensor_cosine_count": sum(value < plan["minimum_sample_cosine"] for value in cosines),
                                 "qualifies": qualifying})
    else:
        if args.arm is None:
            cli.error("--stage main requires --arm")
        write_json(args.output, run_case(args, plan, args.arm, resume=args.resume, instrument=False))


if __name__ == "__main__":
    main()
