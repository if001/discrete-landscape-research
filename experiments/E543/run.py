"""Closed-loop learning from different representations of a fixed BP signal."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.run import parser, run
from experiments.E542.run import settings
from lowbit_learning.signals import SignalStudy


if __name__ == "__main__":
    options = settings("E543")
    study = options["counter_study"]
    cli = parser("E543")
    cli.set_defaults(interval=study["validation_interval"])
    run(cli.parse_args(), dict.fromkeys(study["methods"], SignalStudy), options)
