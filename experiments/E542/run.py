"""Closed-loop learning for evidence accumulation versus instant transitions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.run import config, parser, run
from experiments.E541.run import read_plan
from lowbit_learning.counter_study import CounterStudy


def settings(experiment):
    study = read_plan(experiment)
    return config() | {"counter_study": study}


if __name__ == "__main__":
    options = settings("E542")
    study = options["counter_study"]
    cli = parser("E542")
    cli.set_defaults(interval=study["validation_interval"])
    run(cli.parse_args(), dict.fromkeys(study["methods"], CounterStudy), options)
