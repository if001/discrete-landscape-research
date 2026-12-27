"""Archive independent-seed training before opening the new test set."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import archive, trial, unique_run
from experiments.E541.run import read_plan


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def rates_for(study, task):
    return {name: rates[task] for name, rates in study["reference_rates"].items()} | {
        name: option["lr"] for name, option in study["methods"].items()
    }


def run_task(task, cfg, identity, smoke, drive_runs):
    with TemporaryDirectory(prefix="e546-") as scratch:
        root = Path(scratch)
        seeds = [100] if smoke else cfg["confirmation_seeds"]
        steps = 4 if smoke else cfg["confirmation_steps"]
        results = [trial("E546", task, name, rate, seed, steps, root, batch=2 if smoke else None,
                         extra=("--best-validation",))
                   for name, rate in rates_for(cfg, task).items() for seed in seeds]
        summary = root / "screen.json"
        summary.write_text(json.dumps({"task": task, "rows": results, "config_sha256": identity,
                                        "smoke": smoke}, indent=2))
        stage = "smoke" if smoke else task.lower()
        receipt = archive(drive_runs / "E546" / f"E546-{stage}-{unique_run()}", root, summary)
        print(json.dumps(receipt), flush=True)
        return receipt

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--reuse", type=Path, action="append", default=[])
    args = p.parse_args()
    cfg = read_plan("E546")
    identity = digest(ROOT / "configs/experiments/E546.json")
    if not cfg["selection_locked"] or len(cfg["methods"]) > 2:
        p.error("The E546 candidates and settings must be committed before training")
    if args.output.exists():
        raise FileExistsError(args.output)
    receipts = {}
    for saved in args.reuse:
        with ZipFile(saved) as zipped:
            summary = json.loads(zipped.read("screen.json"))
        task = summary["task"]
        if summary["config_sha256"] != identity or summary["smoke"] or task in receipts:
            raise ValueError(f"Incompatible E546 archive: {saved}")
        expected = {(name, seed) for name in rates_for(cfg, task) for seed in cfg["confirmation_seeds"]}
        if {(row["method"], row["seed"]) for row in summary["rows"]} != expected:
            raise ValueError(f"Incomplete E546 archive: {saved}")
        receipts[task] = {"path": str(saved), "sha256": digest(saved), "runs": len(summary["rows"])}
    tasks = [task for task in (["D4"] if args.smoke else cfg["tasks"]) if task not in receipts]
    with ThreadPoolExecutor(max_workers=1 if args.smoke else cfg["cpu_jobs"]) as executor:
        pending = {task: executor.submit(run_task, task, cfg, identity, args.smoke, args.drive_runs)
                   for task in tasks}
        for task, outcome in pending.items():
            receipts[task] = outcome.result()
    with args.output.open("x") as output:
        json.dump({"config_sha256": identity, "receipts": receipts, "smoke": args.smoke}, output, indent=2)


if __name__ == "__main__":
    main()
