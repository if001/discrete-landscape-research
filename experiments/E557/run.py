"""Compare continuous RMS, STE and exact fractional evidence on natural text."""

import argparse
import json
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import artifacts, read
from lowbit_learning.lm.runner import execute


ROOT = Path(__file__).resolve().parents[2]


def checks(runs, plan, config):
    rows = {}
    for arm, (experiment, name, method, rate) in plan["references"].items():
        source = runs / experiment / name
        record = read(source / "config.json")
        ident = record["training_identity"]
        env = ident["environment"]
        expected = (method, rate, plan["seed"], plan["dataset_sha256"], config["model"], plan["gpu"], str(torch.__version__))
        actual = tuple(ident[k] for k in ("method", "rate", "seed", "dataset_sha256", "model")) + (env["gpu"], env["torch"])
        if actual != expected:
            raise ValueError(f"{arm} historical training differs")
        curve = [p for p in read(source / "done.json")["curve"] if p["tokens"] <= plan["tokens"] + 6144]
        if curve[-1]["tokens"] < plan["tokens"]:
            raise ValueError(f"{arm} historical training has incomplete budget")
        rows[arm] = {"run_id": name, "curve": curve}
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--stage", choices=("smoke", "main", "summary"), required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E557.json")
    config = read(ROOT / "configs/experiments/E548.json")
    config["phase14"] = plan
    config["budget"]["main_tokens"] = plan["tokens"]
    config["train"].update(minimum_code_rms=plan["floor"], counter_diagnostics=True)
    if torch.cuda.get_device_name() != plan["gpu"]:
        raise ValueError("Incorrect GPU")
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset identity differs")
    runs = args.drive / "runs"
    stage = "main" if args.stage == "summary" else args.stage
    rows = checks(runs, plan, config)
    for arm, method in plan["arms"].items():
        data, resume = artifacts(runs, plan, stage, method, plan["seed"], plan["strength"], "E557")
        if data is None and args.stage != "summary":
            try:
                torch.cuda.empty_cache()
                path = execute(config, "E557", dataset, runs, method, plan["seed"], plan["strength"], stage, "cuda", resume)
                data = read(path / "done.json")
            except FloatingPointError as exc:
                print(f"{arm} stopped: {exc}", flush=True)
                continue
        if data is None:
            raise ValueError(f"Missing result for {arm}")
        rows[arm] = data
    if args.stage == "summary":
        expected = [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in rows["C0"]["curve"]]
        if any(expected != [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in r["curve"]]
               for r in rows.values() if "failed" not in r):
            raise ValueError("Evaluation positions differ")
        print(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
