"""Exercise 100M training, an early smoke switch and exact checkpoint replay."""

import argparse
import math
import os
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import METHOD, ROOT
from experiments.E567.run import settings_for
from lowbit_learning.lm.runner import execute, write_json


def checkpoint(folder):
    return Path(read(folder / "done.json")["final_checkpoint"])


def equal_tree(first, second):
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(equal_tree(first[key], second[key]) for key in first)
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(equal_tree(a, b) for a, b in zip(first, second, strict=True))
    if torch.is_tensor(first):
        return torch.equal(first, second)
    return first == second


def verified_r0_smoke(runs, ids, plan, cfg):
    prefix, split, full = (runs / "E569" / run_id for run_id in ids)
    for folder, resume, steps in ((prefix, None, plan["smoke_prefix_updates"]),
                                  (split, str(checkpoint(prefix)), 2 * plan["smoke_prefix_updates"]),
                                  (full, None, 2 * plan["smoke_prefix_updates"])):
        old = read(folder / "config.json")
        old_env = old["environment"]
        if (old["config"]["train"] != cfg["train"] or old["config"]["model"] != cfg["model"]
                or old["config"]["phase16_scale"] != cfg["phase16_scale"] or old["resume"] != resume
                or old["training_identity"]["method"] != "R0" or old["training_identity"]["seed"] != plan["seeds"][0]
                or not old_env.get("deterministic_algorithms") or old_env.get("gpu") != torch.cuda.get_device_name()
                or old_env["torch"] != str(torch.__version__) or old_env["cuda"] != torch.version.cuda
                or read(folder / "done.json")["step"] != steps):
            raise ValueError("The saved AdamW smoke does not match this replay")
    return prefix, split, full


def config_for_arm(plan, arm, microbatch, smoke):
    _, cfg, source = settings_for("P15" if arm == "R0" else arm)
    cfg["model"] = plan["model"]
    cfg["train"]["microbatch_sequences"] = microbatch
    cfg["budget"]["smoke_updates"] = plan["smoke_prefix_updates"]
    cfg["budget"]["main_tokens"] = plan["main_tokens"]
    if arm == "R0":
        cfg["train"].pop("matrix_pulse")
        cfg["train"]["finer_matrix_grid"] = False
    else:
        cfg["train"]["matrix_width_switch"] = {
            "start_tokens": plan["smoke_switch_tokens"] if smoke else 8000000,
            "new_width": 4,
            "new_strength": .2,
        }
    if smoke:
        cfg["train"]["deterministic_replay"] = plan["deterministic_smoke"]
    cfg["phase16_scale"] = {"plan": plan, "arm": arm}
    return cfg, source


def verify_restart(full, split, method):
    uninterrupted, restarted = [torch.load(checkpoint(folder), map_location="cpu", weights_only=True)
                                 for folder in (full, split)]
    for key in ("learner", "position", "step", "tokens", "cpu_rng", "cuda_rng"):
        if not equal_tree(uninterrupted[key], restarted[key]):
            raise ValueError(f"{method} checkpoint restart differed in {key}")
    if uninterrupted["curve"][-1]["nll"] != restarted["curve"][-1]["nll"]:
        raise ValueError(f"{method} checkpoint restart validation differed")
    if method != "R0":
        switch = restarted["matrix_switch_record"]
        if switch is None or restarted["learner"]["matrix_pulse"]["width"] != 4:
            raise ValueError("Smoke did not exercise the width switch")
        if method in ("B", "C", "D") and not restarted["learner"]["signal_history"]:
            raise ValueError(f"{method} is missing its persistent signal history")


def run_budget(runs, cfg, dataset, arm, seed, budget, resume=None):
    cfg["budget"]["main_tokens"] = budget
    max_batch_tokens = cfg["train"]["batch_sequences"] * cfg["model"]["context"]
    for file in sorted((runs / "E569").glob(f"*-main-*-{seed}-*/progress.json"), reverse=True):
        cfg_file = read(file.parent / "config.json")
        if cfg_file["config"]["phase16_scale"] != cfg["phase16_scale"] or cfg_file["config"]["train"] != cfg["train"]:
            continue
        state = read(file)
        if (file.parent / "done.json").is_file() and budget <= state["tokens"] < budget + max_batch_tokens:
            return file.parent
        path = state["last_checkpoint"]
        if path and Path(path).is_file() and state["tokens"] < budget:
            resume = Path(path)
            break
    method, rate = ("R0", .0003) if arm == "R0" else (METHOD, .05)
    torch.cuda.empty_cache()
    return execute(cfg, "E569", dataset, runs, method, seed, rate, "main", "cuda", resume)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--comparison", type=Path, required=True)
    cli.add_argument("--stage", choices=("smoke", "main"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--smoke-result", type=Path)
    cli.add_argument("--reuse-r0", nargs=3, metavar=("PREFIX_RUN", "RESUMED_RUN", "CONTINUOUS_RUN"))
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E569.json")
    confirmation = read(args.comparison)
    selected = confirmation["eligible_for_scale"]
    smoke = args.stage == "smoke"
    if smoke and plan["deterministic_smoke"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if not smoke and not selected:
        raise ValueError("Short 100M training requires E568 to pass")
    # Even a confirmed arm below the quality gate can be checked mechanically.
    mechanically_selected = selected
    if not selected and confirmation["selected"]:
        best = max(confirmation["selected"], key=lambda arm: min(
            row["ppl_improvement"] for row in confirmation["results"][arm].values()))
        mechanically_selected = [best]
    arms = ["R0", "P15", *(mechanically_selected if smoke else selected)]
    microbatches = plan["microbatches"] if smoke else [read(args.smoke_result)["microbatch"]]
    runs = args.drive / "runs"
    for microbatch in microbatches:
        results = {}
        try:
            configs = {}
            for arm in arms:
                cfg, source = config_for_arm(plan, arm, microbatch, smoke)
                data = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
                if data.name != source["dataset_sha256"]:
                    raise ValueError("Incorrect dataset manifest")
                method, rate = ("R0", .0003) if arm == "R0" else (METHOD, .05)
                seed = plan["seeds"][0]
                torch.cuda.empty_cache()
                if smoke:
                    if args.reuse_r0 and arm == "R0" and microbatch == microbatches[0]:
                        prefix, split, full = verified_r0_smoke(runs, args.reuse_r0, plan, cfg)
                    else:
                        prefix = execute(cfg, "E569", data, runs, method, seed, rate, "smoke", "cuda")
                        split = execute(cfg, "E569", data, runs, method, seed, rate, "smoke", "cuda", checkpoint(prefix))
                        cfg["budget"]["smoke_updates"] *= 2
                        full = execute(cfg, "E569", data, runs, method, seed, rate, "smoke", "cuda")
                    verify_restart(full, split, arm)
                    diagnostics = read(full / "diagnostics.json")
                    sampled_pulses = None
                    switch_point = None
                    if arm != "R0":
                        sampled_pulses = sum(tensor.get("threshold_count", 0) for sample in diagnostics
                                             for tensor in sample["per_tensor"].values())
                        if sampled_pulses == 0:
                            raise ValueError("Smoke produced no observed update pulses")
                        saved_switch = read(full / "matrix-width-switch.json")
                        switch_point = {key: saved_switch[key] for key in ("step", "tokens", "before", "after")}
                    parameters = read(full / "config.json")["parameters"]
                    if not 80_000_000 <= parameters <= 120_000_000:
                        raise ValueError("The scale model is outside the planned parameter range")
                    trace = read(full / "progress.json")
                    results[arm] = dict(full=read(full / "done.json"), replay_run=split.name,
                        prefix_run=prefix.name, memory=trace["training_memory_peaks"],
                        timed_tokens=trace["timed_tokens_after_warmup"],
                        timed_seconds=trace["training_seconds_after_warmup"],
                        parameters=parameters, checkpoint_replay=True, sampled_pulses=sampled_pulses,
                        matrix_width_switch=switch_point)
                else:
                    configs[arm] = (cfg, data)
            if not smoke:
                for seed in plan["seeds"]:
                    prefixes = {}
                    for arm, (cfg, data) in configs.items():
                        prefix = run_budget(runs, cfg, data, arm, seed, plan["main_tokens"] // 2)
                        prefixes[arm] = prefix
                    if not all(math.isfinite(read(folder / "done.json")["curve"][-1]["nll"])
                               for folder in prefixes.values()):
                        raise ValueError("The 8M learning stability check failed")
                    for arm, (cfg, data) in configs.items():
                        finish = run_budget(runs, cfg, data, arm, seed, plan["main_tokens"], checkpoint(prefixes[arm]))
                        results.setdefault(arm, {})[str(seed)] = read(finish / "done.json")
                    candidate, prior = (results[key][str(seed)]["curve"][-1] for key in (selected[0], "P15"))
                    if candidate["ppl"] > (1 - plan["independent_seed_minimum_gain"]) * prior["ppl"]:
                        break
        except torch.cuda.OutOfMemoryError:
            if not smoke or microbatch == microbatches[-1]:
                raise
            print(f"Retry all arms at a smaller common microbatch after CUDA OOM at {microbatch}", flush=True)
            continue
        write_json(args.output, {"microbatch": microbatch, "stage": args.stage, "results": results})
        return


if __name__ == "__main__":
    main()
