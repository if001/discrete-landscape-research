"""Measure saved autograd storage separately from persistent state."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E525.run import dataset_set
from experiments.E533.run import engine
from experiments.E538.diagnose import SavedTensors
from experiments.E544.run import PackedStudy
from experiments.E546.run import configuration
from experiments.E546.train import rates_for


def bytes_of(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def measure(task, study):
    seed = study["confirmation_seeds"][0]
    results = {}
    for name, rate in rates_for(study, task).items():
        cfg = configuration(name)
        size = cfg["learning"]["batch_size"]
        sets, _ = dataset_set(task, cfg["learning"], cfg["ref"])
        model = engine(name, cfg, seed, rate, dict.fromkeys(study["methods"], PackedStudy))
        examples = sets["train"][:size]
        tracker = SavedTensors()
        with torch.autograd.graph.saved_tensors_hooks(tracker.pack, lambda saved: saved.tensor):
            result = model.step(examples)
        decoded = None
        if hasattr(model, "codes"):
            decoded = bytes_of(model.codes.decode().values())
            gradient_estimate = decoded
        else:
            gradient_estimate = bytes_of(model.model.parameters())
        results[name] = {"saved_autograd_storage_peak": tracker.peak, "decoded_parameter_bytes": decoded,
                         "dense_fp32_gradient_bytes": gradient_estimate, "persistent": model.memory(),
                         "nominal_update_signal": result.get("signal_counts"), "seed": seed, "batch": size}
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    cfg = configuration("R0")
    torch.set_num_threads(cfg["plan"]["threads"])
    results = {task: measure(task, cfg["counter_study"]) for task in ("D3", "D4")}
    with args.output.open("x") as file:
        json.dump(results, file, indent=2)
