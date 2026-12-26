"""Run feedback diagnostics outside of the timing and selection runs."""

import argparse
import json
from pathlib import Path

from run import METHODS
from experiments.E533.run import config, dataset_set, engine
from lowbit_learning.blocks import local_grad
from lowbit_learning.interfaces import nll

import torch
from torch.nn import functional as F


def diagnose(task, seed):
    cfg = config()
    dataset, _ = dataset_set(task, cfg["learning"], cfg["ref"])
    batch, withheld = dataset["train"][:16], dataset["train"][16:32]
    reference = engine("R3", cfg, seed, 0.2)
    decoded = reference.codes.decode(gradients=True)
    full = local_grad(nll(reference.codes.logits(batch[:, :-1], decoded), batch[:, 1:]), decoded)
    base = float(nll(reference.logits(withheld[:, :-1]), withheld[:, 1:]))
    results = {}
    for method in ("R3", "C-block", "C-dense", "C-shuffle", "C-matrix"):
        model = engine(method, cfg, seed, 0.2, METHODS)
        signal = full if method == "R3" else model.signal(batch)[0]
        a = torch.cat([signal[key].flatten() for key in full])
        b = torch.cat([value.flatten() for value in full.values()])
        # One lattice step on equal numbers of interior coordinates per parameter.
        # This matches L0 and L2 for all arms despite the different parameter scales.
        changed = 0
        distance_sq = 0.
        for key, before in model.codes.q.items():
            eligible = (before.flatten() > model.codes.bounds[0]) & (before.flatten() < model.codes.bounds[1])
            indices = eligible.nonzero().flatten()
            count = indices.numel() // 10
            if count:
                gradient = signal[key].flatten()[indices]
                local = gradient.abs().topk(count).indices
                step = torch.where(gradient[local] >= 0, -1, 1)
                before.view(-1)[indices[local]] += step.to(before.dtype)
                changed += count
                distance_sq += count * model.codes.scales[key]**2
        final = float(nll(model.logits(withheld[:, :-1]), withheld[:, 1:]))
        results[method] = {"cosine": float(F.cosine_similarity(a, b, dim=0)),
                           "sign_match": float((a.sign() == b.sign()).float().mean()),
                           "heldout_delta_nll": final - base, "l0": changed, "l2": distance_sq**0.5}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.write_text(json.dumps({task: diagnose(task, 100) for task in ("D1", "D4")}, indent=2))
