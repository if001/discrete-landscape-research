"""Give the FP32 update signal the same rate selection budget as reduced signals."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import save
from experiments.E541.run import read_plan
from experiments.E543.sweep import measured, nll


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive-runs", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    args = cli.parse_args()
    cfg = read_plan("E543")
    base, method = cfg["fixed_rate"], "grad-fp32"
    with ZipFile(args.pilot) as saved:
        prior = [row for row in json.loads(saved.read("screen.json"))["rows"] if row["method"] == method]
    with TemporaryDirectory(prefix="e543-reference-") as path:
        root = Path(path)
        rows = [measured(task, method, rate, cfg["pilot_seed"], cfg["pilot_steps"], root)
                for rate in cfg["rate_candidates"] for task in cfg["tasks"]]
        objective = {rate: mean(nll(row) for row in rows + prior if row["lr"] == rate)
                     for rate in [base, *cfg["rate_candidates"]]}
        rate = min(objective, key=objective.get)
        save(args.drive_runs, "E543", "reference-pilot", rows, root, selected=rate, objective=objective)
        if rate != base:
            rows = [measured(task, method, rate, seed, cfg["screening_steps"], root)
                    for task in cfg["tasks"] for seed in cfg["screening_seeds"]]
            save(args.drive_runs, "E543", "reference-tuned", rows, root, selected=rate)
