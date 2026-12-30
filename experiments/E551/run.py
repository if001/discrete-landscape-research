"""Run the E551 diagnostic on the pinned E548 data and Tesla T4."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch

from experiments.E548.sweep import stage_data
from lowbit_learning.lm.data import Packs
from lowbit_learning.lm.runner import execute, write_json

from .frequency import references


ROOT = Path(__file__).resolve().parents[2]
BASE_METHOD = {"A0": ("R0", .0003), "Q0": ("R1", .0003), "D0-original": ("D-counter", 12.8)}


def read(path):
    return json.loads(path.read_text())


def settings():
    plan = read(ROOT / "configs/experiments/E551.json")
    config = read(ROOT / "configs/experiments" / plan["base_config"])
    config.update(phase13={"experiment": "E551", **plan})
    config["budget"]["smoke_updates"] = plan["smoke_updates"]
    config["budget"]["pilot_tokens"] = plan["pilot_tokens"]
    config["budget"]["main_tokens"] = plan["confirmation_tokens"]
    config["train"]["pilot_validation_tokens"] = [1000000, plan["pilot_tokens"]]
    return plan, config


def baselines(runs, plan, config, dataset):
    result = {}
    for arm, run_id in plan["reference_runs"].items():
        folder = runs / "E548" / run_id
        saved = read(folder / "config.json")
        identity = saved["training_identity"]
        method, rate = BASE_METHOD[arm]
        env = identity["environment"]
        comparable = (identity["dataset_sha256"] == dataset.name
                      and identity["model"] == config["model"]
                      and identity["method"] == method and identity["rate"] == rate
                      and identity["seed"] == plan["confirmation_seed"]
                      and identity["batch"] == config["train"]["batch_sequences"]
                      and identity["microbatch"] == config["train"]["microbatch_sequences"]
                      and identity["warmup"] == config["train"]["warmup_updates"]
                      and env["tf32_enabled"] == config["train"]["allow_tf32"]
                      and env["torch"] == str(torch.__version__)
                      and env["cuda"] == torch.version.cuda and env["gpu"] == plan["gpu"])
        if not comparable:
            raise ValueError(f"Reference {arm} differs in training identity")
        previous = read(folder / "done.json")
        curve = []
        for point in previous["curve"]:
            curve.append(point)
            if point["tokens"] >= plan["confirmation_tokens"]:
                break
        if not curve or curve[-1]["tokens"] < plan["confirmation_tokens"]:
            raise ValueError(f"Reference {arm} is missing the confirmation budget")
        checkpoint = folder / f"checkpoint-{curve[-1]['step']:07d}.pt"
        if not checkpoint.is_file():
            raise ValueError(f"Reference {arm} is missing its matched checkpoint")
        result[arm] = {"run_id": run_id, "curve": curve, "rate": rate, "checkpoint": str(checkpoint)}
    return result


def artifacts(runs, plan, stage, method, seed, rate, experiment="E551"):
    folder = runs / experiment
    resume = None
    for path in sorted(folder.glob(f"*-{stage}-{method}-{seed}-*/config.json"), reverse=True):
        metadata = read(path)
        ident = metadata["training_identity"]
        if (ident["rate"] != rate or ident["dataset_sha256"] != plan["dataset_sha256"]
                or metadata["environment"].get("gpu") != plan["gpu"]):
            continue
        if (path.parent / "done.json").is_file():
            return read(path.parent / "done.json"), None
        if (path.parent / "failed.json").is_file():
            fail = read(path.parent / "failed.json")
            if fail["type"] == "FloatingPointError":
                return {"run_id": path.parent.name, "failed": fail}, None
            raise RuntimeError(f"Inspect {path.parent / 'failed.json'} before relaunching")
        progress = path.parent / "progress.json"
        if resume is None and progress.is_file():
            checkpoint = read(progress)["last_checkpoint"]
            if checkpoint and Path(checkpoint).is_file():
                resume = Path(checkpoint)
    return None, resume


def select(runs, plan):
    result = {}
    for arm, condition in plan["arms"].items():
        rows = []
        for rate in condition["rates"]:
            data, _ = artifacts(runs, plan, "pilot", condition["method"], plan["pilot_seed"], rate)
            if data is None:
                raise ValueError(f"Missing pilot result for {arm} at {rate}")
            if "failed" in data:
                rows.append({"rate": rate, "run_id": data["run_id"], "failed": data["failed"]})
            else:
                rows.append({"rate": rate, "run_id": data["run_id"], **data["curve"][-1]})
        passed = [row for row in rows if "nll" in row]
        result[arm] = {"results": rows, "selected_rate": min(passed, key=lambda r: (r["nll"], r["rate"]))["rate"]
                       if passed else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "pilot", "select", "main", "reference", "summary"), required=True)
    args = parser.parse_args()
    plan, config = settings()
    if torch.cuda.get_device_name() != plan["gpu"]:
        raise ValueError(f"Expected {plan['gpu']}, got {torch.cuda.get_device_name()}")
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    if dataset.name != plan["dataset_sha256"]:
        raise ValueError("Dataset manifest differs from the experiment plan")
    runs = args.drive / "runs"
    if args.stage == "select":
        print(json.dumps(select(runs, plan), ensure_ascii=False, allow_nan=False))
        return
    reference = baselines(runs, plan, config, dataset)
    if args.stage == "reference":
        result = references(Packs(dataset), plan["ngram_alpha"])
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-frequency-" + uuid4().hex[:8]
        folder = runs / "E551" / run_id
        folder.mkdir(parents=True, exist_ok=False)
        result.update(dataset_sha256=dataset.name, matching_controls=reference, run_id=run_id)
        write_json(folder / "references.json", result)
        print(json.dumps(result, allow_nan=False))
        return

    stage = "main" if args.stage == "summary" else args.stage
    seed = plan["confirmation_seed"] if stage == "main" else plan["pilot_seed"]
    results = {}
    for arm, condition in plan["arms"].items():
        if stage == "main":
            rate = plan["selected_rates"][arm]
            if rate is None:
                continue
            if arm == "D0" and rate == BASE_METHOD["D0-original"][1]:
                results[arm] = reference["D0-original"]
                continue
            rates = [rate]
        else:
            rates = condition["rates"] if stage == "pilot" else condition["rates"][1:2]
        for rate in rates:
            method = condition["method"]
            data, resume = artifacts(runs, plan, stage, method, seed, rate)
            if data is None and args.stage != "summary":
                try:
                    torch.cuda.empty_cache()
                    path = execute(config, "E551", dataset, runs, method, seed, rate, stage, "cuda", resume)
                    data = read(path / "done.json")
                except FloatingPointError as failure:
                    print(f"{arm} {rate} failed: {failure}", flush=True)
                    continue
            if data is None:
                raise ValueError(f"Missing confirmation result for {arm}")
            results[arm] = {"rate": rate, **data}
    if args.stage == "summary":
        expected = [(p["tokens"], p["step"], p["evaluation_tokens"]) for p in reference["A0"]["curve"]]
        for row in (*reference.values(), *results.values()):
            if "failed" not in row and expected != [(p["tokens"], p["step"], p["evaluation_tokens"]) for p in row["curve"]]:
                raise ValueError("Confirmation comparisons differ in tokens, steps, or evaluation size")
        print(json.dumps({"reference": reference, "confirmation": results}, allow_nan=False))


if __name__ == "__main__":
    main()
