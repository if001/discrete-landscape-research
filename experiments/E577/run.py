"""Resume 16.9M baselines to the E572 97.6M logical training compute budget."""

import argparse
import math
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT, config_for
from experiments.E572.run import setup, summary
from lowbit_learning.lm.compute_accounting import DecoderCompute
from lowbit_learning.lm.data import Packs
from lowbit_learning.lm.runner import execute, write_json


def with_compute(points, identity):
    accounting = DecoderCompute.from_specification(identity["model"])
    return [point | {"compute": accounting.snapshot(point["step"] * identity["batch"], identity["model"]["context"])}
            for point in points]


def lineage(run, report):
    history = []
    while run is not None:
        metadata = read(run / "config.json")
        progress = read(run / "progress.json")
        history.append({"run": str(run), "commit": metadata["commit"], "environment": metadata["environment"],
                        "end_step": progress["step"], "training_seconds": progress["training_seconds"],
                        "training_peaks": progress["training_memory_peaks"]})
        prior = metadata["resume"]
        run = Path(prior).parent if prior else None
    report["lineage"] = list(reversed(history))
    report["training_seconds_from_initialization"] = sum(record["training_seconds"] for record in history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "main"), required=True)
    parser.add_argument("--arm", choices=("R0", "P15"), required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(ROOT / "configs/experiments/E577.json")
    runs = args.drive / "runs"
    large_plan, _, _, _, _ = setup("P15", plan["large_tokens"])
    large_rows = summary(runs, large_plan, plan["seed"], plan["large_tokens"])["rows"]
    large = {}
    for arm, row in large_rows.items():
        identity = row["config"]["training_identity"]
        checkpoint = torch.load(row["done"]["final_checkpoint"], map_location="cpu", weights_only=True)
        if checkpoint["position"] != row["done"]["step"] * identity["batch"]:
            raise ValueError("E572 checkpoint position does not match the fixed input shape")
        large[arm] = {"curve": with_compute(row["done"]["curve"], identity), "run": row["run"],
                      "capacity": row["done"]["capacity"], "training_peaks": row["progress"]["training_memory_peaks"],
                      "training_seconds": row["done"]["training_seconds"]}
        del checkpoint
    target = large["R0"]["curve"][-1]["compute"]["core_flops"]
    if target != large["P15"]["curve"][-1]["compute"]["core_flops"]:
        raise ValueError("The large runs have different compute budgets")
    source_folder = runs / plan["resume_runs"][args.arm]
    source_done = read(source_folder / "done.json")
    source_config = read(source_folder / "config.json")
    identity = source_config["training_identity"]
    _, cfg = config_for("D8-wide")
    cfg["model"] = identity["model"]
    if args.arm == "P15":
        cfg["train"]["matrix_width_switch"] = source_config["config"]["train"]["matrix_width_switch"]
    else:
        cfg["train"].pop("matrix_pulse")
        cfg["train"]["finer_matrix_grid"] = False
    data = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
    packs = Packs(data)
    if packs.identity != identity["dataset_sha256"]:
        raise ValueError("The small-model dataset differs from its source")
    core = DecoderCompute.from_specification(identity["model"])
    batch, context = identity["batch"], identity["model"]["context"]
    batch_flops = core.snapshot(batch, context)["core_flops"]
    updates = (target + batch_flops // 2) // batch_flops
    sequences = updates * batch
    available = packs.manifest["splits"]["train"]["sequences"]
    if sequences > available:
        raise ValueError("The comparison would repeat training rows")
    cfg["budget"].update(main_updates=updates, main_tokens=sequences * context + 1)
    cfg["train"].update(compute_accounting=True, single_data_pass=True,
                        validation_tokens=plan["small_validation_tokens"])
    cfg["phase18_compute_budget"] = {"target_core_flops": target, "available_train_rows": available}
    folder = execute(cfg, "E577", data, runs, identity["method"], plan["seed"], identity["rate"],
                     args.stage, "cuda", args.resume or Path(source_done["final_checkpoint"]))
    done = read(folder / "done.json")
    if args.stage == "main" and done["step"] != updates:
        raise ValueError("The run did not reach the closest effective-batch boundary")
    result = {"arm": args.arm, "run": str(folder), "done": done, "large": large,
              "target_step": updates, "target_flops": target, "available_rows": available,
              "actual_minus_target_flops": done["compute"]["core_flops"] - target,
              "progress": read(folder / "progress.json")}
    lineage(folder, result)
    if args.stage == "main":
        small_nll = done["curve"][-1]["nll"]
        large_nll = large[args.arm]["curve"][-1]["nll"]
        result["large_minus_small_nll"] = large_nll - small_nll
        result["large_over_small_ppl"] = math.exp(large_nll - small_nll)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
