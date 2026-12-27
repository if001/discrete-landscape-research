"""Serial Phase 10 pilot, reference refresh, and matched-budget screening."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import ROOT, config, dataset_set
from experiments.E513.run import ngram


REFERENCES = {"R0": 0.002, "R1": 0.002, "R2": 0.001, "R3": 0.2, "R4": 0.001}


def archive(directory, source, *extra):
    path = source / (directory.name + ".zip")
    inputs = [p for p in source.glob("*/*/*") if p.is_file()]
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=3) as output:
        for entry in sorted(inputs):
            output.write(entry, entry.relative_to(source / directory.parent.name))
        for entry in extra:
            output.write(entry, entry.name)
    destination = directory.parent / (directory.name + ".zip")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as saved, path.open("rb") as local:
        shutil.copyfileobj(local, saved)
    with destination.open("rb") as saved, path.open("rb") as local:
        digest = hashlib.file_digest(saved, "sha256").hexdigest()
        if digest != hashlib.file_digest(local, "sha256").hexdigest():
            raise IOError(f"Checksum mismatch: {destination}")
    path.unlink()
    return {"path": str(destination), "sha256": digest, "runs": sum(entry.name == "metadata.json" for entry in inputs)}


def trial(experiment, task, method, rate, seed, steps, runs, seconds=None, batch=None, modules="", interval=None, extra=()):
    command = [sys.executable, f"experiments/{experiment}/run.py"]
    if modules:
        command.append(modules)
    command += ["--task", task, "--method", method,
               "--rate", str(rate), "--seed", str(seed), "--steps", str(steps), "--output-root", str(runs)]
    if seconds is not None:
        command += ["--seconds", str(seconds)]
    if batch is not None:
        command += ["--batch", str(batch)]
    if interval is not None:
        command += ["--interval", str(interval)]
    command.extend(extra)
    proc = subprocess.run(command, cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE,
                          env=os.environ | {name: "1" for name in
                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    path = Path(proc.stdout.strip().splitlines()[-1])
    row = json.loads((path / "summary.json").read_text()) | {"run_id": path.name}
    print(experiment, task, method, seed, steps, seconds, row["curve"][-1]["nll"], path.name, flush=True)
    return row


def unique_run():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]


def save(location, experiment, stage, rows, runs, **metadata):
    summary = runs / "screen.json"
    summary.write_text(json.dumps({"rows": rows, **metadata}, indent=2))
    result = archive(location / experiment / f"{experiment}-{stage}-{unique_run()}", runs, summary)
    summary.unlink()
    print(json.dumps(result), flush=True)
    shutil.rmtree(runs / experiment)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment")
    p.add_argument("--drive-runs", required=True, type=Path)
    p.add_argument("--seconds-json", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--timed-only", action="store_true", help="Resume E533 after a saved equal-data stage")
    args = p.parse_args()
    cfg = config()
    plan = cfg["plan"]
    tasks = plan["tasks"]
    all_rates = json.loads((ROOT / "configs" / "experiments" / f"{args.experiment}.json").read_text())["rates"]
    with tempfile.TemporaryDirectory(prefix="phase10-") as scratch:
        runs = Path(scratch)
        if args.smoke:
            methods = REFERENCES if args.experiment == "E533" else all_rates
            rows = [trial(args.experiment, "D4", method, 0.2, 100, 2, runs, batch=2) for method in methods]
            save(args.drive_runs, args.experiment, "smoke", rows, runs)
            return
        if args.experiment == "E533":
            rates = {task: REFERENCES for task in tasks}
        else:
            pilot = [trial(args.experiment, task, method, rate, plan["pilot_seed"], plan["pilot_steps"], runs)
                     for task in tasks for method, rates_ in all_rates.items() for rate in rates_]
            rates = {task: {method: min((r for r in pilot if r["task"] == task and r["method"] == method),
                                         key=lambda r: r["curve"][-1]["nll"])["lr"] for method in all_rates}
                     for task in tasks}
            save(args.drive_runs, args.experiment, "pilot", pilot, runs, selected=rates)
        seeds, steps = plan["screening_seeds"], plan["screening_steps"]
        if args.timed_only and args.experiment != "E533":
            p.error("--timed-only supports the fixed reference rates")
        data = [] if args.timed_only else [trial(args.experiment, task, method, rate, seed, steps, runs)
                 for task in tasks for method, rate in rates[task].items() for seed in seeds]
        thresholds = {"selected": rates}
        if args.experiment == "E533" and not args.timed_only:
            times = {task: statistics.median(row["training_seconds"] for row in data
                           if row["task"] == task and row["method"] == "R0") for task in tasks}
        else:
            if args.seconds_json is None:
                p.error("--seconds-json is required with an existing time calibration")
            times = json.loads(args.seconds_json.read_text())
        if args.experiment == "E533":
            splits, tags = dataset_set("D4", cfg["learning"], cfg["ref"])
            thresholds["short_context"] = ngram(splits["train"].numpy(), splits["validation"].numpy(),
                                                tags["validation"], 2, cfg["ref"]["model"]["vocab"])
        if args.experiment == "E533" and not args.timed_only:
            output = args.seconds_json or args.drive_runs / "E533" / f"time-{unique_run()}.json"
            with output.open("x") as file:
                json.dump(times, file)
        if not args.timed_only:
            save(args.drive_runs, args.experiment, "equal-data", data, runs, seconds=times, **thresholds)
        timed = [trial(args.experiment, task, method, rate, seed, steps, runs, times[task])
                 for task in tasks for method, rate in rates[task].items() for seed in seeds]
        save(args.drive_runs, args.experiment, "equal-time", timed, runs, seconds=times, **thresholds)


if __name__ == "__main__":
    main()
