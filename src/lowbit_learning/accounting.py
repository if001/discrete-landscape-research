"""Measure unique backing storage and logical packed capacities."""

from collections.abc import Mapping

import numpy as np
import torch


def tensors(tree):
    if torch.is_tensor(tree) or isinstance(tree, np.ndarray):
        yield tree
    elif isinstance(tree, Mapping):
        for value in tree.values():
            yield from tensors(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            yield from tensors(value)


def memory(categories, packed=None):
    packed = packed or {}
    seen = set()
    result = {}
    for name, items in categories.items():
        actual = bits = 0
        for item in tensors(items):
            if torch.is_tensor(item):
                if item.is_meta:
                    continue
                storage = item.untyped_storage()
                pointer, size = storage.data_ptr(), storage.nbytes()
            else:
                owner = item
                while isinstance(owner.base, np.ndarray):
                    owner = owner.base
                pointer, size = owner.__array_interface__["data"][0], owner.nbytes
            key = pointer, size
            if key in seen:
                continue
            seen.add(key)
            actual += size
            bits += packed[name] * (item.numel() if torch.is_tensor(item) else item.size) if name in packed else size * 8
        result[name] = {"actual_bytes": actual, "logical_bits": bits}
    return result
