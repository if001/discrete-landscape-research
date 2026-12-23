"""Map each quantized parameter to a deterministic model, layer, or functional group."""

from collections import defaultdict

import numpy as np


def groups_for(names, sizes, partition):
    groups = defaultdict(list)
    beginning = 0
    for name, count in zip(names, sizes, strict=True):
        parts = name.split(".")
        if not count:
            continue
        if partition == "global":
            key = "model"
        elif parts[0] != "blocks":
            key = parts[0]
        elif partition == "layer":
            key = ".".join(parts[:2])
        elif partition == "function":
            key = ".".join(parts[:2]) + (
                ".attention" if parts[2] in ("self_attn","norm1") else ".ffn")
        else:
            raise ValueError(f"Unknown grouping: {partition}")
        groups[key].append(np.arange(beginning, beginning+count,dtype=np.intp))
        beginning += count
    return {key: np.concatenate(parts) for key, parts in groups.items()}


def group_index(groups, size):
    result = np.full(size, -1, dtype=np.intp)
    for i, axes in enumerate(groups.values()):
        if (result[axes]>=0).any():
            raise ValueError("Groups overlap")
        result[axes]=i
    if (result < 0).any():
        raise ValueError("Some weight axes have no group")
    return result
