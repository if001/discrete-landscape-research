"""Reproduce the five Phase 10 reference methods without changing their updates."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.run import ROOT, config, parser, run


def read_plan(experiment):
    return json.loads((ROOT / "configs" / "experiments" / f"{experiment}.json").read_text())


if __name__ == "__main__":
    cli = parser("E541")
    study = read_plan("E541")
    cli.set_defaults(interval=study["validation_interval"])
    settings = config() | {"reproduction": study}
    run(cli.parse_args(), None, settings)
