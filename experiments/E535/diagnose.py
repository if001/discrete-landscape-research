"""Screen the shuffled target direction at the locked identity-method rate."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.screen import config, save, trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-runs", required=True, type=Path)
    parser.add_argument("--pilot", required=True, type=Path)
    args = parser.parse_args()
    plan = config()["plan"]
    with ZipFile(args.pilot) as source:
        selected = json.loads(source.read("screen.json"))["selected"]
    with tempfile.TemporaryDirectory(prefix="phase10-b-shuffle-") as staging:
        runs = Path(staging)
        rows = [trial("E535", task, "B-shuffle", selected[task]["B-identity"], plan["pilot_seed"],
                      plan["pilot_steps"], runs) for task in plan["tasks"]]
        save(args.drive_runs, "E535", "shuffle", rows, runs)


if __name__ == "__main__":
    main()
