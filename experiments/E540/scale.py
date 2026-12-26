"""Run the predeclared CPU shape/precision comparison serially."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from run import ROOT, plan
from experiments.E533.screen import save


def trial(task, size, bits, method, rate, seed, runs, steps, batch=None):
    command = [sys.executable, "experiments/E540/run.py", "--task", task, "--size", size, "--bits", str(bits),
               "--method", method, "--rate", str(rate), "--seed", str(seed), "--steps", str(steps),
               "--output-root", str(runs)]
    if batch is not None:
        command += ["--batch", str(batch)]
    env = os.environ | {key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    output = subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True, env=env).stdout
    run = Path(output.strip().splitlines()[-1])
    params = json.loads((run / "config.json").read_text())["ref"]["model"]
    row = json.loads((run / "summary.json").read_text())
    width, ff, vocab, layers = (params[key] for key in ("width", "ff_width", "vocab", "layers"))
    count = (layers * (4*width**2 + 2*width*ff + 9*width + ff) + 2*vocab*width + vocab + 2*width)
    row |= {"run_id": run.name, "size": size, "bits": bits if method != "R0" else 32, "parameters": count}
    print(task, size, bits, method, seed, row["curve"][-1]["nll"], row["training_seconds"], run.name, flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-runs", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cfg = plan()
    candidates = json.loads((ROOT / cfg["candidate_from"]).read_text())["selected"]
    decision = cfg["decision"]
    name = decision["candidate"]
    candidate = next(row for row in candidates if row["method"] == name)
    artifact = args.drive_runs / "E539" / decision["confirmation_result"]
    with artifact.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != decision["confirmation_sha256"]:
            raise ValueError("E539 test artifact does not match the locked E540 decision")
    steps = 2 if args.smoke else cfg["cpu_steps"]
    seeds = [100] if args.smoke else cfg["seeds"]
    tasks = ["D4"] if args.smoke else cfg["tasks"]
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix="phase10-scale-") as staging:
            runs = Path(staging)
            results = []
            for size in cfg["model_sizes"]:
                conditions = [("R0", cfg["calibration_bits"], cfg["r0_rate"])] + [
                    (name, bits, candidate["rates"]["D4"]) for bits in cfg["bits"]]
                for method, bits, rate in conditions:
                    for seed in seeds:
                        results.append(trial(task, size, bits, method, rate, seed, runs, steps, 2 if args.smoke else None))
            save(args.drive_runs, "E540", "smoke" if args.smoke else task.lower(),
                 results, runs, candidate=name, steps=steps)


if __name__ == "__main__":
    main()
