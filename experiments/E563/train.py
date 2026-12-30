"""Continue the same E562 checkpoint with fixed or reduced matrix pulse width."""

import argparse
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.summarize import collect
from experiments.E562.train import METHOD, ROOT, config_for
from lowbit_learning.lm.runner import execute


def reset_trigger(runs, threshold):
    for file in sorted((runs / "E563").glob("*/matrix-width-switch.json")):
        header = read(file.parent / "config.json")
        case = header["config"]["phase15_continuation"]
        if header["stage"] == "smoke" and case["arm"] == "narrower":
            switch = read(file)
            if abs(switch["after"]["nll"] - switch["before"]["nll"]) >= threshold:
                return {"smoke_run_id": file.parent.name, "observed": switch["after"]["nll"] - switch["before"]["nll"]}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--arm", choices=("fixed", "narrower", "fixed-reset", "narrower-reset"), required=True)
    parser.add_argument("--stage", choices=("smoke", "main"), required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    switch_plan = read(ROOT / "configs/experiments/E563.json")
    runs = args.drive / "runs"
    result = collect(runs)
    selected = result["selected"]
    if selected != switch_plan["source_arm"]:
        raise ValueError("The fixed E563 source arm must pass the E562 gate")
    plan, config = config_for(selected)
    config["phase15_continuation"] = {"plan": switch_plan, "arm": args.arm}
    config["budget"].update(main_tokens=switch_plan["main_tokens"], smoke_updates=switch_plan["smoke_updates"])
    reset = args.arm.endswith("-reset")
    narrower = args.arm.startswith("narrower")
    source = plan["arms"][selected]
    if narrower or reset:
        config["train"]["matrix_width_switch"] = {
            "start_tokens": plan["main_tokens"],
            "new_width": switch_plan["new_width"] if narrower else source["width"],
            "new_strength": switch_plan["new_strength"] if narrower else source["strength"]}
    if reset:
        reset_plan = read(ROOT / "configs/experiments/E563-reset.json")
        trigger = reset_trigger(runs, reset_plan["absolute_switch_nll_threshold"])
        if trigger is None:
            raise ValueError("Reset controls require a large measured immediate NLL jump")
        config["phase15_continuation"]["reset_control"] = {"plan": reset_plan, "trigger": trigger}
        config["train"]["matrix_width_switch"]["reset_counter"] = True
    prior_run = Path(result["rows"][selected]["run"])
    prior = read(prior_run / "done.json")
    checkpoint = args.resume or Path(prior["final_checkpoint"])
    if args.resume and args.resume.parent.parent != runs / "E563":
        raise ValueError("An explicit resume must refer to a checkpoint within E563")
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset manifest differs from the plan")
    torch.cuda.empty_cache()
    execute(config, "E563", dataset, runs, METHOD, plan["seed"], plan["arms"][selected]["strength"],
            args.stage, "cuda", checkpoint)


if __name__ == "__main__":
    main()
