"""Summarize the paired continuation and isolate the immediate switch effect."""

import argparse
from pathlib import Path

import torch

from experiments.E551.run import read
from experiments.E562.summarize import snapshot
from experiments.E562.train import ROOT
from experiments.E563.train import reset_trigger
from lowbit_learning.lm.runner import write_json


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(ROOT / "configs/experiments/E563.json")
    runs = args.drive / "runs"
    reset_plan = read(ROOT / "configs/experiments/E563-reset.json")
    reset = reset_trigger(runs, reset_plan["absolute_switch_nll_threshold"])
    arms = ["fixed", "narrower"]
    if reset is not None:
        arms.extend(("fixed-reset", "narrower-reset"))
    rows = {}
    for file in sorted((args.drive / "runs/E563").glob("*/done.json")):
        path = file.parent
        entry = read(path / "config.json")
        config = entry["config"]["phase15_continuation"]
        if entry["stage"] != "main" or config["plan"] != plan:
            continue
        arm = config["arm"]
        result = read(file)
        switched = arm != "fixed"
        width = plan["new_width"] if arm.startswith("narrower") else entry["training_identity"]["matrix_pulse"]["width"]
        final = result["curve"][-1]
        if not plan["main_tokens"] <= final["tokens"] < plan["main_tokens"] + 6144:
            raise ValueError(f"{arm} ended outside the planned budget")
        check = torch.load(result["final_checkpoint"], map_location="cpu", weights_only=True)
        if check["learner"]["matrix_pulse"]["width"] != width:
            raise ValueError(f"{arm} checkpoint width is incorrect")
        history = [entry["resume"]]
        while Path(history[-1]).parent.parent == path.parent:
            history.append(read(Path(history[-1]).parent / "config.json")["resume"])
        rows[arm] = dict(run=str(path), commit=entry["commit"], source_checkpoint=history[-1],
                         done=result, progress=read(path / "progress.json"),
                         diagnostics=snapshot(path, entry, final, width, include_grid=True),
                         switch=read(path / "matrix-width-switch.json") if switched else None)
    if any(arm not in rows for arm in arms):
        raise ValueError(f"Missing E563 results: {sorted(set(arms) - rows.keys())}")
    fixed = rows["fixed"]
    for arm in arms:
        if fixed["source_checkpoint"] != rows[arm]["source_checkpoint"]:
            raise ValueError("Paired continuations started at different checkpoints")
    positions = [[(p["step"], p["tokens"], p["evaluation_tokens"]) for p in rows[key]["done"]["curve"]]
                 for key in arms]
    if any(position != positions[0] for position in positions[1:]):
        raise ValueError("Validation positions differ")
    nll = {arm: rows[arm]["done"]["curve"][-1]["nll"] for arm in arms}
    deltas = {"narrower_minus_fixed": nll["narrower"] - nll["fixed"]}
    candidates = ["fixed", "narrower"]
    if reset is not None:
        deltas["narrower_reset_minus_fixed_reset"] = nll["narrower-reset"] - nll["fixed-reset"]
        if nll["narrower-reset"] < min(nll["fixed"], nll["fixed-reset"]):
            candidates.append("narrower-reset")
    write_json(args.output, {"rows": rows, "nll_deltas": deltas, "reset_trigger": reset,
                             "winner": min(candidates, key=nll.get)})


if __name__ == "__main__":
    main()
