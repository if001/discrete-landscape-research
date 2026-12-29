"""Stage verified token data once and run E548 conditions serially."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from lowbit_learning.lm.data import sha256


def stage_data(source, cache):
    cache.mkdir(parents=True, exist_ok=True)
    identity = sha256(source / "manifest.json")
    target = cache / identity
    if target.is_dir():
        return target
    tmp = cache / (identity + "." + uuid4().hex)
    tmp.mkdir()
    try:
        shutil.copy2(source / "manifest.json", tmp)
        manifest = json.loads((tmp / "manifest.json").read_text())
        if sha256(tmp / "manifest.json") != identity:
            raise ValueError("Manifest changed during staging")
        for name in ("train.bin", "validation.bin"):
            shutil.copy2(source / name, tmp)
            if sha256(tmp / name) != manifest["files"][name]:
                raise ValueError("Dataset checksum mismatch: " + name)
        os.rename(tmp, target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return target


def existing_results(runs, stage):
    completed, resumable = {}, {}
    for header in sorted((runs / "E548").glob("*/config.json")):
        record = json.loads(header.read_text())
        if record["stage"] == stage:
            identity = record["training_identity"]
            env = record["environment"]
            key = (identity["method"], identity["seed"], identity["rate"], env.get("gpu"), identity["dataset_sha256"])
            run = header.parent
            if (run / "done.json").is_file():
                completed[key] = run
            elif (run / "progress.json").is_file() and not (run / "failed.json").is_file():
                progress = json.loads((run / "progress.json").read_text())
                path = progress["last_checkpoint"]
                if path and Path(path).is_file():
                    resumable[key] = path
    return completed, resumable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "pilot", "main"), required=True)
    parser.add_argument("--gpu", required=True)
    args = parser.parse_args()

    actual_gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if actual_gpu != args.gpu:
        raise ValueError(f"Expected {args.gpu!r}, actual GPU is {actual_gpu!r}")
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs/experiments/E548.json").read_text())
    dataset = stage_data(args.drive / "data" / config["data"]["version"], args.cache)
    runs = args.drive / "runs"
    done, resumable = existing_results(runs, args.stage)
    for method, rates in config["methods"].items():
        if args.stage == "main":
            pairs = [(seed, config["selected_rates"][method]) for seed in config["seeds"]["main"]]
        else:
            pairs = [(config["seeds"]["pilot"], rate) for rate in (rates if args.stage == "pilot" else rates[1:2])]
        for seed, rate in pairs:
            key = (method, seed, rate, args.gpu, dataset.name)
            if key in done:
                print("Existing", done[key], flush=True)
                continue
            command = [sys.executable, "-m", "experiments.E548.run", "--dataset", str(dataset),
                       "--runs", str(runs), "--method", method, "--seed", str(seed), "--rate", str(rate),
                       "--stage", args.stage]
            if key in resumable:
                command.extend(["--resume", resumable[key]])
            subprocess.run(command, check=True, cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")})


if __name__ == "__main__":
    main()
