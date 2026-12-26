"""Measure peak storage held by autograd and local loss agreement separately."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import config, dataset_set, engine
from lowbit_learning.interfaces import nll
from lowbit_learning.local_learning import LocalCE


class SavedTensors:
    def __init__(self):
        self.owners = Counter()
        self.total = 0
        self.peak = 0

    class Saved:
        def __init__(self, tensor, tracker):
            self.tensor = tensor.detach()
            self.tracker = tracker
            storage = tensor.untyped_storage()
            self.key = (storage.data_ptr(), storage.nbytes())
            if tracker.owners[self.key] == 0:
                tracker.total += self.key[1]
                tracker.peak = max(tracker.peak, tracker.total)
            tracker.owners[self.key] += 1

        def __del__(self):
            self.tracker.owners[self.key] -= 1
            if self.tracker.owners[self.key] == 0:
                self.tracker.total -= self.key[1]

    def pack(self, tensor):
        return self.Saved(tensor, self)


def measure(task):
    cfg = config()
    sets, _ = dataset_set(task, cfg["learning"], cfg["ref"])
    size = cfg["learning"]["batch_size"]
    methods = ("R3", "E-local")
    results = {}
    for method in methods:
        model = engine(method, cfg, 100, 0.2, {"E-local": LocalCE})
        batch, heldout = sets["train"][:size], sets["train"][size:2*size]
        tracker = SavedTensors()
        before = float(nll(model.logits(heldout[:, :-1]), heldout[:, 1:]))
        with torch.autograd.graph.saved_tensors_hooks(tracker.pack, lambda saved: saved.tensor):
            row = model.step(batch)
        after = float(nll(model.logits(heldout[:, :-1]), heldout[:, 1:]))
        results[method] = {"max_saved_storage_bytes": tracker.peak, "heldout_nll_change": after-before,
                           "train": row}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.write_text(json.dumps({task: measure(task) for task in ("D1", "D4")}, indent=2))
