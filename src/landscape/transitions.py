from time import perf_counter

import numpy as np


def transition_masks(shape):
    coordinates = np.indices(shape).reshape(len(shape), -1).T
    distance = np.abs(coordinates[:, None] - coordinates[None, :])
    axes_changed = np.count_nonzero(distance, axis=-1)
    return {
        "local": distance.sum(axis=-1) == 1,
        "axis_jump": axes_changed == 1,
        "paired_jump": axes_changed == len(shape),
        "unrestricted": axes_changed > 0,
    }


def transition_episode(initial, budget, evaluate, score, allowed, rng, temperature_fraction=0.0):
    """Record evaluated proposals and actual accepted states without access to unobserved Loss."""
    size = len(allowed)
    if not 0 < len(initial) <= budget <= size or len(set(initial)) != len(initial):
        raise ValueError("Invalid initial observations or evaluation budget")
    point = np.empty(budget, dtype=np.intp)
    loss = np.empty(budget)
    elapsed = np.zeros(budget)
    state = np.empty(budget, dtype=np.intp)
    state_loss = np.empty(budget)
    accepted = np.zeros(budget, dtype=bool)
    uphill = np.zeros(budget, dtype=bool)
    restart = np.zeros(budget, dtype=bool)
    seen = np.zeros(size, dtype=bool)
    for i, query in enumerate(initial):
        point[i], loss[i] = query, evaluate(int(query))
        seen[query] = True
        chosen = int(loss[:i + 1].argmin())
        state[i], state_loss[i] = point[chosen], loss[chosen]
    current, current_loss = int(state[len(initial) - 1]), float(state_loss[len(initial) - 1])
    temperature = temperature_fraction * float(np.ptp(loss[:len(initial)]))
    for i in range(len(initial), budget):
        start = perf_counter()
        candidates = np.flatnonzero(allowed[current] & ~seen)
        if candidates.size:
            predicted = score(point[:i], loss[:i])
            query = int(candidates[predicted[candidates].argmin()])
        else:
            query = int(rng.choice(np.flatnonzero(~seen)))
            restart[i] = True
        elapsed[i] = perf_counter() - start
        value = evaluate(query)
        point[i], loss[i] = query, value
        seen[query] = True
        delta = value - current_loss
        take = bool(restart[i] or delta < 0)
        if not take and temperature > 0:
            take = bool(rng.random() < np.exp(-delta / temperature))
        if take:
            accepted[i] = True
            uphill[i] = delta > 0 and not restart[i]
            current, current_loss = query, value
        state[i], state_loss[i] = current, current_loss
    return {
        "point": point, "loss": loss, "elapsed": elapsed, "state_point": state,
        "state_loss": state_loss, "accepted": accepted, "uphill": uphill, "restart": restart,
    }
