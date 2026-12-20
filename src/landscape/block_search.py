from itertools import product
from time import perf_counter

import numpy as np


def block_candidates(current, axes, blocks):
    """Enumerate proposals that change every axis in one prescribed block."""
    candidates = set()
    for block in blocks:
        choices = [[value for value in axes[i] if value != current[i]] for i in block]
        for values in product(*choices):
            candidate = list(current)
            for i, value in zip(block, values, strict=True):
                candidate[i] = value
            candidates.add(tuple(candidate))
    return candidates


def rbf_candidates(observed, losses, candidates, length, ridge):
    points = np.asarray(observed, dtype=float)
    targets = np.asarray(candidates, dtype=float)
    scale = 2 * length**2
    gram = np.exp(-np.sum((points[:, None] - points[None, :]) ** 2, axis=2) / scale)
    gram.flat[::len(points) + 1] += ridge
    average = losses.mean()
    weights = np.linalg.solve(gram, losses - average)
    cross = np.exp(-np.sum((targets[:, None] - points[None, :]) ** 2, axis=2) / scale)
    return average + cross @ weights


def block_episode(axes, initial, budget, evaluate, blocks, length, ridge, rng):
    if len(set(initial)) != len(initial) or not 0 < len(initial) <= budget <= np.prod(list(map(len, axes))):
        raise ValueError("Invalid live search budget or initial points")
    observed = []
    values = []
    seen = set()
    timings = []
    sizes = []
    moved = []
    restarts = []
    for i in range(budget):
        start = perf_counter()
        restart = False
        if i < len(initial):
            point = initial[i]
            n_candidates = 1
            changed = 0
        else:
            current = observed[int(np.argmin(values))]
            choices = sorted(block_candidates(current, axes, blocks) - seen)
            n_candidates = len(choices)
            if choices:
                prediction = rbf_candidates(observed, np.asarray(values), choices, length, ridge)
                point = choices[int(prediction.argmin())]
            else:
                restart = True
                while True:
                    point = tuple(int(rng.choice(axis)) for axis in axes)
                    if point not in seen:
                        break
            changed = sum(a != b for a, b in zip(point, current, strict=True))
        elapsed = perf_counter() - start if i >= len(initial) else 0
        if point in seen:
            raise RuntimeError("Repeated live query")
        value = evaluate(point)
        if not np.isfinite(value):
            raise RuntimeError("Non-finite live objective")
        seen.add(point)
        observed.append(point)
        values.append(value)
        timings.append(elapsed)
        sizes.append(n_candidates)
        moved.append(changed)
        restarts.append(restart)
    return {"points": observed, "loss": values, "candidate_seconds": timings,
            "candidate_count": sizes, "axes_changed": moved, "restarts": restarts}
