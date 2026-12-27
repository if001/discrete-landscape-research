"""Replay identical gradients from a frozen model into each transition rule."""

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
from lowbit_learning.counter_study import CounterStudy


def replay(task, cfg, chosen):
    plan = cfg["counter_study"]
    seed = plan["pilot_seed"]
    anchor = CounterStudy(cfg, seed, plan["fixed_rate"], "counter-T4")
    splits, _ = dataset_set(task, cfg["learning"], cfg["ref"])
    batch_size = cfg["learning"]["batch_size"]
    methods = {(name, plan["fixed_rate"]) for name in plan["methods"]} | set(chosen.items())
    models = {key: CounterStudy(cfg, seed, key[1], key[0]) for key in sorted(methods)}
    totals = {key: Counter() for key in models}
    first = {key: {name: torch.zeros_like(q, dtype=torch.int16) for name, q in model.codes.q.items()}
             for key, model in models.items()}
    rng = np.random.default_rng(seed + 52520)
    withheld = np.random.default_rng(seed + 52588).choice(len(splits["train"]), batch_size, replace=False)
    train = np.setdiff1d(np.arange(len(splits["train"])), withheld)
    for step in range(1, 65):
        batch = splits["train"][rng.choice(train, batch_size, replace=False)]
        gradients, _ = anchor.gradients(batch)
        for key, model in models.items():
            prior = dict(model.codes.q)
            statistics = model.update(gradients)
            totals[key].update({name: value for name, value in statistics.items() if name != "changed_by_parameter"})
            for name, q in model.codes.q.items():
                initial = first[key][name]
                initial[(initial == 0) & (q != prior[name])] = step
            low, high = model.codes.bounds
            totals[key]["at_boundary"] += sum(int(((q == low) | (q == high)).sum()) for q in model.codes.q.values())
    result = []
    for (method, rate), totals_ in totals.items():
        values = torch.cat([target.flatten() for target in first[method, rate].values()])
        active = values[values > 0]
        result.append({"method": method, "lr": rate, "steps": 64, **totals_,
                       "never_changed": float((values == 0).float().mean()),
                       "median_first_step": float(active.median()) if active.numel() else None})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    with ZipFile(args.pilot) as file:
        rates = json.loads(file.read("screen.json"))["matched_rates"]
    cfg = settings("E542")
    with args.output.open("x") as output:
        json.dump({task: replay(task, cfg, selected) for task, selected in rates.items()}, output, indent=2)
