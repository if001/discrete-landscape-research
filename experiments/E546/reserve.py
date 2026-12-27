"""Reserve new nonoverlapping sequences and reproducible intervention pairs."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E525.run import dataset_set
from experiments.E525.verify import locked_pairs
from experiments.E521.run import counterfactual_pair
from experiments.E542.run import settings
from landscape.context_data import generate
from landscape.learning import datasets_for


def points(splits):
    return {tuple(row) for split in splits.values() for row in split.tolist()}


def generated_test(task, cfg, seed, count=None):
    ref = cfg["ref"]
    sizes = ref["data"] if count is None else ref["data"] | {"test": count}
    if task == "D2":
        configured = cfg["learning"] | {"data_seed": seed}
        return datasets_for(task, configured, ref | {"data": sizes})["test"].numpy(), None
    return generate(task, sizes, ref["model"]["context"], seed)["test"]


def make_pairs(task, images, tags, count, forbidden, seed):
    rng = np.random.default_rng([seed, 546, 3 if task == "D3" else 4])
    pairs = []
    occupied = set(forbidden)
    available = list(rng.permutation(len(images)))
    for index in available:
        try:
            source, change, position = counterfactual_pair(task, images[index:index+1], tags[index:index+1],
                                                           rng, occupied)
        except ValueError:
            continue
        occupied.add(tuple(change))
        pairs.append((source, change, position))
        if len(pairs) == count:
            return pairs
    raise ValueError(f"{task}: only {len(pairs)} distinct interventions could be formed")


def reserve(task, cfg):
    old, flags = dataset_set(task, cfg["learning"], cfg["ref"])
    if task == "D1":
        return old, flags, [], {"split": "native_d1", "sequences": len(old["test"]), "pairs": 0}
    plan = cfg["counter_study"]
    known = points(old)
    earlier, earlier_flags = generated_test(task, cfg, cfg["plan"]["reserve_data_seed"])
    previous_mask = np.array([tuple(row) not in known for row in earlier])
    previous = earlier[previous_mask]
    known.update(tuple(row) for row in previous)
    if flags is not None:
        older_pairs = locked_pairs(task, old | {"test": torch.from_numpy(previous)},
                                   flags | {"test": earlier_flags[previous_mask]})
        known.update(tuple(after) for _, after, _ in older_pairs)
    raw, raw_tags = generated_test(task, cfg, plan["reserve_data_seed"], 4 * plan["test_sequences"])
    keep = []
    for index, row in enumerate(raw):
        key = tuple(row)
        if key not in known:
            keep.append(index)
            known.add(key)
        if len(keep) == plan["test_sequences"]:
            break
    if len(keep) != plan["test_sequences"]:
        raise ValueError(f"Insufficient distinct reserved sequences for {task}")
    new, tags = raw[keep], None if raw_tags is None else raw_tags[keep]
    pairs = [] if tags is None else make_pairs(task, new, tags, plan["pairs"], known, plan["reserve_data_seed"])
    digest = hashlib.sha256(new.astype("<i8").tobytes())
    if tags is not None:
        digest.update(tags.astype("<i8").tobytes())
        for source, change, position in pairs:
            digest.update(np.append(source, change).astype("<i8").tobytes())
            digest.update(int(position).to_bytes(4, "little"))
    spec = {"split": f"reserve_{plan['reserve_data_seed']}", "sequences": len(new), "pairs": len(pairs),
            "sha256": digest.hexdigest()}
    return old | {"test": torch.from_numpy(new)}, None if flags is None else flags | {"test": tags}, pairs, spec


if __name__ == "__main__":
    cfg = settings("E546")
    print(json.dumps({task: reserve(task, cfg)[-1] for task in cfg["counter_study"]["tasks"]}, indent=2))
