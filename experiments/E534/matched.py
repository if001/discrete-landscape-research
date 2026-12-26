"""Measure the C-matrix control with exactly the field's selected rate."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import config, save, trial


def selection(path):
    with ZipFile(path) as file:
        return json.loads(file.read("screen.json"))["selected"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-runs", required=True, type=Path)
    parser.add_argument("--field-pilot", required=True, type=Path)
    parser.add_argument("--matrix-pilot", required=True, type=Path)
    parser.add_argument("--time-budget", required=True, type=Path)
    args = parser.parse_args()
    plan = config()["plan"]
    field, matrix = selection(args.field_pilot), selection(args.matrix_pilot)
    times = json.loads(args.time_budget.read_text())
    for mode in ("data", "time"):
        with tempfile.TemporaryDirectory(prefix="phase10-a-control-") as scratch:
            runs = Path(scratch)
            rows = []
            for task in plan["tasks"]:
                rates = set(field[task].values()) - {matrix[task]["C-matrix"]}
                for rate in sorted(rates):
                    for seed in plan["screening_seeds"]:
                        rows.append(trial("E534", task, "C-matrix", rate, seed, plan["screening_steps"], runs,
                                          None if mode == "data" else times[task]))
            if rows:
                save(args.drive_runs, "E534", "matched-" + mode, rows, runs, seconds=times)


if __name__ == "__main__":
    main()
