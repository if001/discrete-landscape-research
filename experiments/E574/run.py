"""Profile ordinary 97.6M training and test releasing fully accumulated gradients."""

import argparse
import os
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E569.run import equal_tree
from experiments.E572.run import setup
from lowbit_learning.lm.memory_profile import ProfiledLearner
from lowbit_learning.lm.runner import execute, write_json


def train(args, plan, arm, mode, updates, resume=None):
    scale, src, cfg, method, rate = setup(arm, 8000000)
    cfg["budget"]["smoke_updates"] = updates
    cfg["train"].update(memory_profile=mode)
    if mode != "profile":
        cfg["train"]["deterministic_replay"] = True
    dataset = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
    if dataset.name != src["dataset_sha256"]:
        raise ValueError("Wrong dataset manifest")
    samples = plan["ordinary_samples"] if mode == "profile" else plan["paired_samples"]
    holder = []

    def factory(*values, **options):
        learner = ProfiledLearner(*values, profiling_mode=mode, samples=samples, **options)
        holder.append(learner)
        return learner

    torch.cuda.empty_cache()
    folder = execute(cfg, "E574", dataset, args.drive / "runs", method, scale["seed"], rate, "smoke",
                     "cuda", resume, learner_factory=factory)
    profile = {"trace": holder[0].trace, "gradient_samples": holder[0].gradient_trace}
    write_json(folder / "memory-profile.json", profile)
    info = read(folder / "done.json")
    if read(folder / "config.json")["parameters"] != scale["expected_parameters"]:
        raise ValueError("Wrong model size")
    interval_peaks = [r for r in profile["trace"] if r["step"] > 1]
    alloc = max(interval_peaks, key=lambda p: p["preceding_interval_peak_allocated"])
    return {"run": str(folder), "done": info, "peak_observed": alloc,
            "peak_reserved": max(r["preceding_interval_peak_reserved"] for r in interval_peaks),
            "max_retained_gradient_bytes": max(r["bytes"]["gradients"] for r in profile["trace"]),
            "profile": profile}


def verify_state(reference, actual):
    left, right = (torch.load(row["done"]["final_checkpoint"], map_location="cpu", weights_only=True)
                   for row in (reference, actual))
    compare = {"learner": equal_tree(left["learner"], right["learner"])}
    for key in ("step", "tokens", "position", "cpu_rng", "cuda_rng"):
        compare[key] = equal_tree(left[key], right[key])
    compare["nll_difference"] = right["curve"][-1]["nll"] - left["curve"][-1]["nll"]
    return compare


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--stage", choices=("A", "B", "A-control"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E574.json")
    updates = plan["updates"]
    if args.stage == "A-control":
        rows = {}
        for arm in ("R0", "P15"):
            scale, src, cfg, method, rate = setup(arm, 8000000)
            cfg["budget"]["smoke_updates"] = updates
            data = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
            if data.name != src["dataset_sha256"]:
                raise ValueError("Wrong dataset manifest")
            torch.cuda.empty_cache()
            folder = execute(cfg, "E574", data, args.drive / "runs", method, scale["seed"], rate, "smoke", "cuda")
            rows[arm] = {"run": str(folder), "done": read(folder / "done.json"),
                         "progress": read(folder / "progress.json")}
        write_json(args.output, {"rows": rows})
        return
    if args.stage == "A":
        rows = {arm: train(args, plan, arm, "profile", updates) for arm in ("R0", "P15")}
        write_json(args.output, {"rows": rows})
        return
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    standard = train(args, plan, "P15", "paired", updates)
    streamed = train(args, plan, "P15", "stream", updates)
    prefix = train(args, plan, "P15", "stream", plan["resume_prefix_updates"])
    resumed = train(args, plan, "P15", "stream", updates - plan["resume_prefix_updates"],
                    Path(prefix["done"]["final_checkpoint"]))
    diagnostics_a = standard["profile"]["gradient_samples"]
    diagnostics_b = streamed["profile"]["gradient_samples"]
    difference = max(abs(x-y) for step, entry in diagnostics_a.items() for name, gradient in entry.items()
                     for x,y in zip(gradient, diagnostics_b[step][name], strict=True))
    equivalent = verify_state(standard, streamed)
    replay = verify_state(streamed, resumed)
    def passed(result):
        return result["nll_difference"] == 0 and all(x for key,x in result.items() if key != "nll_difference")
    write_json(args.output, {"rows": {"paired": standard, "stream": streamed, "prefix": prefix, "resumed": resumed},
                             "ordinary_and_stream": equivalent, "stream_replay": replay,
                             "max_sampled_gradient_difference": difference,
                             "passed": passed(equivalent) and passed(replay)
                                       and difference <= plan["maximum_sampled_gradient_error"]})


if __name__ == "__main__":
    main()
