"""Compare continuous and integer transitions for P15's fixed RMS rule."""

import argparse
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import METHOD, ROOT, config_for
from lowbit_learning.lm.runner import execute, write_json


def settings(arm):
    plan = read(ROOT / "configs/experiments/E570.json")
    source, config = config_for("D8-wide")
    config["phase17"] = {"plan": plan, "arm": arm}
    config["budget"].update(main_tokens=plan["main_tokens"], smoke_updates=plan["smoke_updates"])
    if plan["arms"][arm]:
        config["train"]["matrix_dynamics"] = plan["arms"][arm]
    return plan, config, source


def candidates(runs, arm, stage, plan):
    for file in sorted((runs / "E570").glob(f"*-{stage}-*/config.json"), reverse=True):
        if read(file)["config"].get("phase17") == {"plan": plan, "arm": arm}:
            yield file.parent


def summary(runs, plan):
    rows = {}
    for arm in plan["arms"]:
        folder = next((p for p in candidates(runs, arm, "main", plan) if (p / "done.json").exists()), None)
        if folder is None:
            raise ValueError(f"E570 main is incomplete for {arm}")
        rows[arm] = folder
    rows.update({label: runs / source for label, source in plan["references"].items()})
    comparison = {}
    positions = None
    for arm, folder in rows.items():
        done, config = (read(folder / f"{entry}.json") for entry in ("done", "config"))
        curve = [p for p in done["curve"] if p["tokens"] < plan["main_tokens"] + 6144]
        observed = [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in curve]
        if positions is None:
            positions = observed
        if positions != observed or curve[-1]["tokens"] < plan["main_tokens"]:
            raise ValueError(f"Mismatched E570 budget for {arm}")
        identity = config["training_identity"]
        keys = ("dataset_sha256", "model", "batch", "microbatch", "seed")
        if comparison and any(comparison["A1"]["identity"][key] != identity[key] for key in keys):
            raise ValueError(f"Mismatched E570 identity for {arm}")
        if arm in plan["arms"] and comparison and (
                config["initial_quantization"] != comparison["A1"]["initial_quantization"]
                or abs(curve[0]["nll"] - comparison["A1"]["curve"][0]["nll"]) > 1e-5):
            raise ValueError(f"Mismatched decoded initialization for {arm}")
        diagnostics = read(folder / "diagnostics.json")[-1]["per_tensor"]
        scales = config["scales"]
        # Shape names are shared with the common calibrated decoder.
        matrices = {k: v for k, v in diagnostics.items() if k.endswith(".weight") and ".norm" not in k and not k.startswith("norm.")}
        total_l1 = sum(v.get("cumulative_real_l1", v.get("cumulative_code_distance", 0) * scales[k])
                       for k, v in matrices.items()) if matrices else None
        total_sq = sum(v.get("cumulative_real_squared", v.get("cumulative_squared_code_distance", 0) * scales[k]**2)
                       for k, v in matrices.items()) if matrices else None
        comparison[arm] = {"run": str(folder), "curve": curve, "identity": identity,
                           "initial_quantization": config["initial_quantization"], "done": done,
                           "progress": read(folder / "progress.json"), "matrix_l1": total_l1,
                           "matrix_squared": total_sq, "matrix_last_diagnostics": matrices}
    base, trial = (comparison[arm]["curve"] for arm in ("A1", "A3"))
    gain = base[-1]["nll"] - trial[-1]["nll"]
    stable = trial[-1]["nll"] <= trial[-2]["nll"]
    return {"rows": comparison, "a3_nll_gain": gain, "a3_stable": stable,
            "advance_e571": stable and gain >= plan["minimum_nll_improvement"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--stage", choices=("smoke", "main", "summary"), required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    plan, _, source = settings("A1")
    runs = args.drive / "runs"
    if args.stage == "summary":
        write_json(args.output, summary(runs, plan))
        return
    for arm in plan["arms"]:
        _, config, _ = settings(arm)
        past = list(candidates(runs, arm, args.stage, plan))
        if any((p / "done.json").is_file() for p in past):
            continue
        resume = None
        if args.stage == "main":
            for p in past:
                if (p / "progress.json").is_file():
                    progress = read(p / "progress.json")
                    path = progress["last_checkpoint"]
                    if path and Path(path).is_file() and progress["tokens"] < plan["main_tokens"]:
                        resume = Path(path)
                        break
        dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
        if dataset.name != source["dataset_sha256"]:
            raise ValueError("Wrong dataset manifest")
        torch.cuda.empty_cache()
        print(arm, flush=True)
        execute(config, "E570", dataset, runs, METHOD, plan["seed"], .05, args.stage, "cuda", resume)


if __name__ == "__main__":
    main()
