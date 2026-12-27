"""Run only the interaction conditions committed in the selected configuration."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import save, trial
from experiments.E541.run import read_plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive-runs", type=Path, required=True)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    cfg = read_plan("E544")
    methods = cfg["methods"]
    if not methods or len(methods) > cfg["max_conditions"]:
        cli.error("Commit the selected validation-based configuration before launching E544")
    for task in (["D4"] if args.smoke else cfg["tasks"]):
        with TemporaryDirectory(prefix="e544-") as scratch:
            root = Path(scratch)
            rows = []
            for name, option in methods.items():
                for seed in ([cfg["pilot_seed"]] if args.smoke else cfg["screening_seeds"]):
                    row = trial("E544", task, name, option["lr"], seed, 4 if args.smoke else cfg["screening_steps"],
                                root, batch=2 if args.smoke else None)
                    observations = json.loads((root / "E544" / row["run_id"] / "observations.json").read_text())
                    totals = Counter()
                    for item in observations:
                        totals.update(item["signal_counts"])
                    rows.append(row | {"signal": dict(totals)})
            stage = "smoke" if args.smoke else f"screen-{task.lower()}"
            save(args.drive_runs, "E544", stage, rows, root)
