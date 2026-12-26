"""Collect transition diagnostics without adding overhead to timed training."""

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import config, dataset_set, engine

import numpy as np
import torch


def observe(task, method, rate, steps):
    cfg = config()
    model = engine(method, cfg, 100, rate)
    splits, _ = dataset_set(task, cfg["learning"], cfg["ref"])
    random = np.random.default_rng(100 + 52520)
    size = cfg["learning"]["batch_size"]
    count = sum(q.numel() for q in model.codes.q.values())
    changes = torch.zeros((count,), dtype=torch.int32)
    first = torch.full((count,), -1, dtype=torch.int32)
    previous = torch.zeros((count,), dtype=torch.int8)
    oscillation = torch.zeros((count,), dtype=torch.int32)
    saturated_rates, change_rates, evidence_occupancy, momentum_rates = [], [], [], []
    for step in range(steps):
        prior = torch.cat([q.flatten() for q in model.codes.q.values()])
        prior_counters = torch.cat([model.codes.counters.get(name, torch.zeros_like(q)).flatten()
                                    for name, q in model.codes.q.items()])
        batch = splits["train"][random.choice(len(splits["train"]), size, replace=False)]
        model.step(batch)
        after = torch.cat([q.flatten() for q in model.codes.q.values()])
        counters = torch.cat([model.codes.counters.get(name, torch.zeros_like(q)).flatten()
                              for name, q in model.codes.q.items()])
        directions = (after - prior).sign()
        moved = directions != 0
        changes += moved
        oscillation += moved & (directions == -previous)
        first[moved & (first < 0)] = step + 1
        previous[moved] = directions[moved]
        low, high = model.codes.bounds
        saturated_rates.append(float(((after == low) | (after == high)).float().mean()))
        change_rates.append(float(moved.float().mean()))
        evidence_occupancy.append(float((counters != 0).float().mean()))
        both = (prior_counters != 0) & (counters != 0)
        momentum_rates.append(float((prior_counters[both].sign() == counters[both].sign()).float().mean())
                              if both.any() else None)
    activated = first >= 0
    return {"unchanged": float((changes == 0).float().mean()),
            "mean_code_changes": float(np.mean(change_rates)),
            "mean_boundary_fraction": float(np.mean(saturated_rates)),
            "median_first_change": float(first[activated].float().median()) if activated.any() else None,
            "oscillations": int(oscillation.sum()), "code_changes": int(changes.sum()),
            "mean_evidence_occupied": float(np.mean(evidence_occupancy)),
            "evidence_sign_persistence": float(np.mean([m for m in momentum_rates if m is not None]))
                                         if any(m is not None for m in momentum_rates) else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", type=Path, required=True, help="JSON of selected task/method rates")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rates = json.loads(args.pilot.read_text())
    report = {task: {name: observe(task, name, rate, 128) for name, rate in chosen.items()}
              for task, chosen in rates.items()}
    args.output.write_text(json.dumps(report, indent=2))
