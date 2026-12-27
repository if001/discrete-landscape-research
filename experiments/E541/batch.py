"""Run and archive the Phase 11 reference comparisons on CPU."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import save, trial
from experiments.E541.run import read_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-runs", type=Path, required=True)
    parser.add_argument("stage", choices=("smoke", "baseline", "legacy"))
    args = parser.parse_args()
    plan = read_plan("E541")
    if args.stage == "smoke":
        spec = plan["smoke"]
        jobs = [("D4", [spec["seed"]], spec["steps"], plan["rates"], spec["batch"])]
    elif args.stage == "baseline":
        jobs = [(task, plan["baseline_seeds"], plan["baseline_steps"], plan["rates"], None)
                for task in plan["tasks"]]
    else:
        spec = plan["legacy_confirmation"]
        rates = {method: plan["rates"][method] for method in spec["methods"]}
        jobs = [(task, [spec["seed"]], spec["steps"], rates, None) for task in plan["tasks"]]
    for task, seeds, steps, rates, batch in jobs:
        with TemporaryDirectory(prefix="e541-") as temp:
            root = Path(temp)
            rows = [trial("E541", task, method, rate, seed, steps, root, batch=batch)
                    for method, rate in rates.items() for seed in seeds]
            save(args.drive_runs, "E541", f"{args.stage}-{task.lower()}", rows, root)


if __name__ == "__main__":
    main()
