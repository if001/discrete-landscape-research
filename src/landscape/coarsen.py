from itertools import product
from time import perf_counter

import numpy as np

from landscape.block_search import rbf_candidates


def screening_points(states, anchor):
    yield anchor
    for dim, axis in enumerate(states):
        for code in axis:
            if code != anchor[dim]:
                yield anchor[:dim] + (code,) + anchor[dim + 1:]


def active_axes(states, anchor, observed, count):
    """Rank one-coordinate sensitivity using only the already queried points."""
    scores = []
    for i, choices in enumerate(states):
        losses = [observed[anchor[:i] + (code,) + anchor[i + 1:]] for code in choices]
        scores.append(float(np.ptp(losses)))
    chosen = sorted(sorted(range(len(states)), key=lambda i: (-scores[i], i))[:count])
    return tuple(chosen), scores


def contexts(anchor, states, retained, mode):
    anchor_context = tuple(anchor[i] for i in range(len(anchor)) if i not in retained)
    if mode == "zero":
        return (tuple(0 for _ in anchor_context),)
    if mode == "fixed":
        return (anchor_context,)
    alternative = tuple(max(states[i], key=lambda code: (abs(code - anchor[i]), code))
                        for i in range(len(anchor)) if i not in retained)
    return anchor_context, alternative


def coarse_episode(states, anchor, budget, evaluator, mode, retained_count, scale, ridge):
    screening = list(screening_points(states, anchor))
    if budget < len(screening):
        raise ValueError("Budget is smaller than the common screening cost")
    seen = {}
    timings = []
    for point in screening:
        seen[point] = evaluator(point)
        timings.append(0.0)
    retained, scores = active_axes(states, anchor, seen, retained_count)
    if mode == "full":
        candidates = {p: (p,) for p in product(*states)}
        baseline = anchor
    else:
        candidates = {}
        hidden = tuple(i for i in range(len(anchor)) if i not in retained)
        possible_contexts = contexts(anchor, states, retained, mode)
        for choices in product(*(states[i] for i in retained)):
            points = []
            for context in possible_contexts:
                point = list(anchor)
                for i, code in zip(retained, choices, strict=True):
                    point[i] = code
                for i, code in zip(hidden, context, strict=True):
                    point[i] = code
                points.append(tuple(point))
            candidates[choices] = tuple(points)
        baseline = tuple(anchor[i] for i in retained)

    def completed():
        return {key: float(np.mean([seen[p] for p in points]))
                for key, points in candidates.items() if all(p in seen for p in points)}

    while len(seen) < budget:
        start = perf_counter()
        observations = completed()
        proposals = tuple(key for key in candidates if key not in observations)
        if not proposals:
            break
        if observations:
            prediction = rbf_candidates(list(observations), np.asarray(list(observations.values())),
                                        proposals, scale, ridge)
            key = proposals[int(prediction.argmin())]
        else:
            key = baseline
        decision_seconds = perf_counter() - start
        for point in candidates[key]:
            if point not in seen:
                seen[point] = evaluator(point)
                timings.append(decision_seconds)
                decision_seconds = 0.0
                if len(seen) == budget:
                    break
    return {"screening": len(screening), "retained": retained, "sensitivity": scores,
            "candidate_keys": len(candidates), "points": list(seen), "loss": list(seen.values()),
            "candidate_seconds": timings}
