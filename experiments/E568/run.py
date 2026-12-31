"""Validate E567 candidates after narrowing and on the independent seed."""

import argparse
import math
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import METHOD, ROOT
from experiments.E567.run import final_rows, settings_for
from lowbit_learning.lm.runner import execute, write_json


def matched_result(folder):
    return read(Path(folder) / "done.json")


def selected_results(runs):
    settings = read(ROOT / "configs/experiments/E568.json")
    prereg, _, _ = settings_for("P15")
    prior = final_rows(runs, prereg)
    return settings, prior


def completed_for(runs, settings, arms):
    rows = {}
    for file in sorted((runs / "E568").glob("*-main-*/done.json")):
        header = read(file.parent / "config.json")
        confirmation = header["config"]["phase16_confirmation"]
        if confirmation["plan"] == settings and confirmation["arm"] in arms:
            rows[confirmation["arm"], header["training_identity"]["seed"]] = file.parent
    return rows


def summarize(runs, settings, selection):
    arms = selection["selected"]
    if not arms:
        return {"selected": [], "results": {}, "eligible_for_scale": [], "reason": "No E567 candidate passed"}
    seeds = settings["seeds"]
    completed = completed_for(runs, settings, arms)
    if set(completed) != {(arm, seed) for arm in arms for seed in seeds}:
        raise ValueError("Not all preregistered candidates have completed both seeds")
    results = {}
    for arm in arms:
        results[arm] = {}
        for seed in seeds:
            references = settings["references"][str(seed)]
            folder = completed[arm, seed]
            candidate = matched_result(folder)
            controls = {key: matched_result(runs / path) for key, path in references.items()}
            identity = read(folder / "config.json")["training_identity"]
            for path in references.values():
                reference = read(runs / path / "config.json")["training_identity"]
                if any(reference[k] != identity[k] for k in ("dataset_sha256", "model", "seed", "batch", "microbatch")):
                    raise ValueError("E568 comparison configurations differ")
            base, adam = (controls[key]["curve"][-1] for key in ("P15", "R0"))
            point = candidate["curve"][-1]
            matched = {(c["curve"][-1]["tokens"], c["curve"][-1]["evaluation_tokens"]) for c in controls.values()}
            if matched != {(point["tokens"], point["evaluation_tokens"])} or point["tokens"] < settings["tokens"]:
                raise ValueError("Final E568 comparison points differ")
            past = next(c for c in candidate["curve"] if settings["switch_tokens"] <= c["tokens"] < settings["switch_tokens"] + 6144)
            gap = base["nll"] - adam["nll"]
            gain = base["nll"] - point["nll"]
            swap = read(folder / "matrix-width-switch.json")
            results[arm][seed] = dict(run=str(folder), curve=candidate["curve"], reference=controls,
                gap_closure=gain/gap if gap > 0 else None, ppl_improvement=1-point["ppl"]/base["ppl"],
                qat_nll_gap=point["nll"]-controls["QAT"]["curve"][-1]["nll"],
                stable=math.isfinite(point["nll"]) and point["nll"] <= past["nll"],
                progress=read(folder / "progress.json"), switch=swap,
                capacity_bytes=sum(row["actual_bytes"] for row in candidate["capacity"].values()))
    eligible = []
    for arm, per_seed in results.items():
        values = list(per_seed.values())
        if all(r["stable"] for r in values) and (
            all(r["gap_closure"] is not None and r["gap_closure"] >= settings["minimum_gap_closure"] for r in values)
            or all(r["ppl_improvement"] >= settings["minimum_ppl_improvement"] for r in values)
        ):
            eligible.append(arm)
    eligible.sort(key=lambda arm: (-min(row["ppl_improvement"] for row in results[arm].values()),
                                  max(row["capacity_bytes"] for row in results[arm].values())))
    return {"selected": arms, "results": results, "eligible_for_scale": eligible[:1]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--stage", choices=("main", "summary"), required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    runs = args.drive / "runs"
    settings, selection = selected_results(runs)
    if args.stage == "summary":
        write_json(args.output, summarize(runs, settings, selection))
        return
    arms = selection["selected"]
    for arm in arms:
        finished = completed_for(runs, settings, arms)
        for seed in settings["seeds"]:
            if (arm, seed) in finished:
                continue
            _, cfg, source = settings_for(arm)
            cfg["phase16_confirmation"] = {"plan": settings, "arm": arm}
            cfg["budget"]["main_tokens"] = settings["tokens"]
            cfg["train"]["validation_tokens"] = sorted(cfg["train"]["validation_tokens"] + [settings["recovery_tokens"]])
            cfg["train"]["matrix_width_switch"] = {
                "start_tokens": settings["switch_tokens"], "new_width": 4, "new_strength": .2}
            dataset = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
            if dataset.name != source["dataset_sha256"]:
                raise ValueError("Incorrect dataset manifest")
            resume = Path(selection["rows"][arm]["checkpoint"]) if seed == settings["seeds"][0] else None
            for file in sorted((runs / "E568").glob(f"*-main-*-{seed}-*/progress.json"), reverse=True):
                header = read(file.parent / "config.json")
                if header["config"]["phase16_confirmation"] != cfg["phase16_confirmation"]:
                    continue
                checkpoint = read(file)["last_checkpoint"]
                if checkpoint and Path(checkpoint).is_file():
                    resume = Path(checkpoint)
                    break
            torch.cuda.empty_cache()
            execute(cfg, "E568", dataset, runs, METHOD, seed, .05, "main", "cuda", resume)


if __name__ == "__main__":
    main()
