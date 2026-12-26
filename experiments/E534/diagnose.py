"""Check local quadratic decisions against cached-head CE, outside training."""

import argparse
import json
from pathlib import Path

from run import METHODS
from experiments.E533.run import config, dataset_set, engine
from lowbit_learning.interfaces import nll

import torch
from torch.nn import functional as F


@torch.no_grad()
def diagnose(task):
    cfg = config()
    sets, _ = dataset_set(task, cfg["learning"], cfg["ref"])
    batch = sets["train"][:16]
    model = engine("A-reset", cfg, 100, 0.2, METHODS)
    original = model.codes.q["output.weight"].clone()
    logits, activations, _ = model.forward_inputs(batch[:, :-1])
    x = activations["output.weight"]
    labels = batch[:, 1:]
    original_value = float(nll(logits, labels))
    weights = model.codes.decode("output.")
    gradient, rows, _ = model.signal(batch)
    model.update(gradient, rows)
    proposal = model.codes.q["output.weight"]
    scale = model.codes.scales["output.weight"]
    output = []
    order = torch.randperm(original.numel(), generator=torch.Generator().manual_seed(534))
    for index in order[:64].tolist():
        row, axis = divmod(index, original.shape[1])
        code = int(original[row, axis])
        candidates = range(max(model.codes.bounds[0], code - 1), min(model.codes.bounds[1], code + 1) + 1)
        losses = {}
        for candidate in candidates:
            weight = weights["weight"].clone()
            weight[row, axis] += scale * (candidate - code)
            losses[candidate] = float(nll(F.linear(x, weight, weights["bias"]), labels))
        chosen = int(proposal[row, axis])
        output.append({"row": row, "column": axis, "original": code, "choice": chosen,
                       "oracle": min(losses, key=losses.get), "choice_delta": losses[chosen] - original_value,
                       "oracle_delta": min(losses.values()) - original_value})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.write_text(json.dumps({task: diagnose(task) for task in ("D1", "D4")}, indent=2))
