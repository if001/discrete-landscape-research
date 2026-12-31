"""Compare signal transformations at the shared pre-switch Phase 15 budget."""

import argparse
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import METHOD, ROOT, config_for
from lowbit_learning.lm.runner import execute, write_json


def settings_for(arm):
    plan = read(ROOT / "configs/experiments/E567.json")
    source, config = config_for("D8-wide")
    config["phase16_selection"] = {"plan": plan, "arm": arm}
    config["budget"].update(main_tokens=plan["main_tokens"], smoke_updates=plan["smoke_updates"])
    if plan["arms"][arm] is not None:
        config["train"]["matrix_signal"] = plan["arms"][arm]
    return plan, config, source


def successful_runs(runs, stage, plan):
    done = {}
    for file in sorted((runs / "E567").glob(f"*-{stage}-*/done.json")):
        header = read(file.parent / "config.json")
        recorded = header["config"].get("phase16_selection")
        if recorded and recorded["plan"] == plan:
            done[recorded["arm"]] = file.parent
    return done


def final_rows(runs, plan):
    paths = successful_runs(runs, "main", plan)
    if set(paths) != plan["arms"].keys():
        raise ValueError(f"Incomplete E567 run set: {sorted(paths)}")
    records = {}
    for arm, folder in (paths | {k: runs / v for k, v in plan["references"].items()}
                       | {"previous P15": runs / plan["p15_reference"]}).items():
        done = read(folder / "done.json")
        header = read(folder / "config.json")
        identity = header["training_identity"]
        diagnostics_path = folder / "diagnostics.json"
        diagnostics = read(diagnostics_path) if diagnostics_path.is_file() else []
        curve = [row for row in done["curve"] if row["tokens"] < plan["main_tokens"] + 6144]
        records[arm] = {"run": str(folder), "curve": curve, "model": identity["model"],
                        "dataset": identity["dataset_sha256"], "seed": identity["seed"], "batch": identity["batch"],
                        "microbatch": identity["microbatch"], "initial": header["initial_quantization"],
                        "capacity": done["capacity"], "capacity_bytes": sum(r["actual_bytes"] for r in done["capacity"].values()),
                        "progress": read(folder / "progress.json"), "diagnostic_at_end": diagnostics[-1] if diagnostics else {},
                        "checkpoint": str(folder / f'checkpoint-{curve[-1]["step"]:07d}.pt')}
        if arm in plan["arms"] and not Path(records[arm]["checkpoint"]).is_file():
            raise ValueError(f"Missing final checkpoint for {arm}")
    baseline = records["P15"]
    def positions(record):
        return [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in record["curve"]]

    for arm, record in records.items():
        if positions(record) != positions(baseline):
            raise ValueError(f"The validation budget differs for {arm}")
        if any(record[k] != baseline[k] for k in ("model", "dataset", "seed", "batch", "microbatch")):
            raise ValueError(f"The comparison identity differs for {arm}")
        if arm in plan["arms"] and record["initial"] != baseline["initial"]:
            raise ValueError(f"The initial code distribution differs for {arm}")
    replay = [
        {"step": a["step"], "tokens": a["tokens"], "nll_difference": a["nll"] - b["nll"],
         "within_atol": abs(a["nll"] - b["nll"]) <= plan["p15_reproduction_atol"]}
        for a, b in zip(baseline["curve"], records["previous P15"]["curve"], strict=True)
    ]
    eligible = []
    for arm in ("A", "B", "C", "D"):
        record = records[arm]
        early, last = record["curve"][-2:]
        record["nll_gain"] = baseline["curve"][-1]["nll"] - last["nll"]
        record["stable"] = last["nll"] <= early["nll"]
        if record["stable"] and record["nll_gain"] >= plan["minimum_nll_gain"]:
            eligible.append(arm)
    selected = []
    if eligible:
        leading = max(records[arm]["nll_gain"] for arm in eligible)
        close = [arm for arm in eligible if leading - records[arm]["nll_gain"] <= plan["near_equivalent_nll"]]
        close.sort(key=lambda arm: (records[arm]["capacity_bytes"], -records[arm]["nll_gain"], arm))
        selected.append(close[0])
        # A–C scale the current signal; D tests a different input direction.
        directional = [arm for arm in close if (arm == "D") != (close[0] == "D")]
        selected.extend(directional[:plan["maximum_selected"] - 1])
    return {"selected": selected, "eligible": eligible, "rows": records, "p15_replay": replay}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--stage", choices=("smoke", "main", "summary"), required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    plan, _, source = settings_for("P15")
    runs = args.drive / "runs"
    if args.stage == "summary":
        write_json(args.output, final_rows(runs, plan))
        return
    finished = successful_runs(runs, args.stage, plan)
    for arm in plan["arms"]:
        if arm in finished:
            continue
        _, cfg, _ = settings_for(arm)
        dataset = stage_data(args.drive / "data" / cfg["data"]["version"], args.cache)
        if dataset.name != source["dataset_sha256"]:
            raise ValueError("Incorrect dataset manifest")
        torch.cuda.empty_cache()
        resume = None
        if args.stage == "main":
            for file in sorted((runs / "E567").glob("*-main-*/progress.json"), reverse=True):
                header = read(file.parent / "config.json")
                if header["config"]["phase16_selection"] != cfg["phase16_selection"]:
                    continue
                prior = read(file)
                latest = prior["last_checkpoint"]
                if latest and Path(latest).is_file() and prior["tokens"] < plan["main_tokens"]:
                    resume = Path(latest)
                    break
        execute(cfg, "E567", dataset, runs, METHOD, plan["seed"], .05, args.stage, "cuda", resume)


if __name__ == "__main__":
    main()
