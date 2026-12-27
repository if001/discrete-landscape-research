"""Compare transformed signals on a shared frozen model and batch stream."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E525.run import dataset_set
from experiments.E542.run import settings
from lowbit_learning.signals import SignalStudy


def measure(task, options, chosen):
    study = options["counter_study"]
    seed = study["pilot_seed"]
    fixed = study["fixed_rate"]
    sets, _ = dataset_set(task, options["learning"], options["ref"])
    size = options["learning"]["batch_size"]
    rng = np.random.default_rng(seed + 52520)
    held = np.random.default_rng(seed + 52588).choice(len(sets["train"]), size, replace=False)
    available = np.setdiff1d(np.arange(len(sets["train"])), held)
    anchor = SignalStudy(options, seed, fixed, "grad-fp32")
    candidates = {(name, chosen_rate): SignalStudy(options, seed, chosen_rate, name)
                  for name, rates in chosen.items() for chosen_rate in rates}
    counts = {key: {"signal": Counter(), "change": Counter(), "by_parameter": Counter()} for key in candidates}
    for _ in range(32):
        batch = sets["train"][rng.choice(available, size, replace=False)]
        gradients, _ = anchor.gradients(batch)
        for key, model in candidates.items():
            delta = model.measured_update(gradients)
            counts[key]["signal"].update(delta.pop("signal_counts"))
            counts[key]["by_parameter"].update(delta.pop("changed_by_parameter"))
            counts[key]["change"].update(delta)
    return [{"method": name, "lr": rate, "steps": 32, **rows}
            for (name, rate), rows in counts.items()]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--pilot", type=Path, required=True)
    args = cli.parse_args()
    options = settings("E543")
    torch.set_num_threads(options["plan"]["threads"])
    with ZipFile(args.pilot) as source:
        chosen = json.loads(source.read("screen.json"))["selected_rates"]
    with args.output.open("x") as output:
        json.dump({task: measure(task, options, chosen) for task in options["counter_study"]["tasks"]}, output, indent=2)
