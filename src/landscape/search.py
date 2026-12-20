from time import perf_counter

import numpy as np

from landscape.surrogate import predict_grid


def neighbors_table(shape):
    neighbors = []
    for index in range(int(np.prod(shape))):
        coord = list(np.unravel_index(index, shape))
        adjacent = []
        for axis, size in enumerate(shape):
            for offset in (-1, 1):
                shifted = coord[axis] + offset
                if 0 <= shifted < size:
                    target = coord.copy()
                    target[axis] = shifted
                    adjacent.append(np.ravel_multi_index(tuple(target), shape))
        neighbors.append(np.asarray(adjacent, dtype=np.intp))
    return neighbors


def uniform(observed, values, unseen, rng):
    return int(rng.choice(unseen))


def coordinate_policy(neighbors):
    center = None
    restarting = False

    def choose(observed, values, unseen, rng):
        nonlocal center, restarting
        visible = dict(zip(observed.tolist(), values.tolist(), strict=True))
        if center is None:
            center = int(observed[values.argmin()])
        if restarting:
            center = int(observed[-1])
            restarting = False
        adjacent = neighbors[center]
        while True:
            improved = [p for p in adjacent if p in visible and visible[p] < visible[center]]
            if not improved:
                break
            center = int(min(improved, key=visible.__getitem__))
            adjacent = neighbors[center]
        candidates = [p for p in adjacent if p not in visible]
        if candidates:
            return int(rng.choice(candidates))
        restarting = True
        return uniform(observed, values, unseen, rng)

    return choose


def greedy_policy(kernel, ridge):
    def choose(observed, values, unseen, rng):
        prediction = predict_grid(kernel, observed, values, ridge)
        return int(unseen[prediction[unseen].argmin()])

    return choose


def budgeted_oracle(truth, budget):
    """Expose one Loss at a time and reject invalid or repeated queries."""
    seen = set()

    def evaluate(index):
        if index < 0 or index >= len(truth):
            raise ValueError("Query outside the grid")
        if index in seen or len(seen) >= budget:
            raise ValueError("Repeated query or evaluation budget exceeded")
        seen.add(index)
        value = float(truth[index])
        if not np.isfinite(value):
            raise ValueError("Non-finite observed Loss")
        return value

    return evaluate


def episode(size, initial, budget, evaluate, policy, rng):
    if not 0 < len(initial) <= budget <= size or len(set(initial)) != len(initial):
        raise ValueError("Invalid initial observations or evaluation budget")
    positions = np.empty(budget, dtype=np.intp)
    losses = np.empty(budget, dtype=np.float64)
    timings = np.zeros(budget, dtype=np.float64)
    seen = np.zeros(size, dtype=bool)
    for i in range(budget):
        if i < len(initial):
            point = int(initial[i])
        else:
            unseen = np.flatnonzero(~seen)
            start = perf_counter()
            point = policy(positions[:i].copy(), losses[:i].copy(), unseen, rng)
            timings[i] = perf_counter() - start
        losses[i] = evaluate(point)
        seen[point] = True
        positions[i] = point
    return positions, losses, timings


def summarize_episodes(truth, points, losses, times, budgets, target_fraction):
    """Analyze achieved results after policies have finished querying."""
    best = np.minimum.accumulate(losses, axis=1)
    optimum = truth.min(axis=1)
    scale = truth.max(axis=1) - optimum
    gaps = np.maximum(best - optimum[:, None], 0)
    relative = np.divide(gaps, scale[:, None], out=np.zeros_like(gaps), where=scale[:, None] > 0)
    output = {}
    for budget in budgets:
        reached = relative[:, :budget] <= target_fraction
        reached_exact = gaps[:, budget - 1] == 0
        first = np.where(reached.any(axis=1), reached.argmax(axis=1) + 1, budget + 1)
        output[budget] = {
            "episodes": len(truth),
            "best_loss_mean": float(best[:, budget - 1].mean()),
            "mean_regret": float(gaps[:, budget - 1].mean()),
            "mean_range_normalized_regret": float(relative[:, budget - 1].mean()),
            "median_range_normalized_regret": float(np.median(relative[:, budget - 1])),
            "reached_target_fraction": float(np.mean(first <= budget)),
            "exact_minimum_fraction": float(np.mean(reached_exact)),
            "mean_evaluations_to_target_capped_at_budget_plus_one": float(first.mean()),
            "mean_candidate_seconds": float(times[:, :budget].sum(axis=1).mean()),
        }
    return output, best, relative
