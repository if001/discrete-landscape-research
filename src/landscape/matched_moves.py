"""Match realized displacement norms across sign-direction generators."""

from functools import lru_cache

import numpy as np


@lru_cache
def walsh(size):
    if size < 1 or size & (size - 1):
        raise ValueError("Walsh support must be a power of two")
    pattern = np.ones((1, 1), dtype=np.int8)
    while len(pattern) < size:
        pattern = np.block([[pattern, pattern], [pattern, -pattern]])
    return pattern


def matched_pool(base, scale, size, target, count, direction, rng):
    """Generate eight directions per shared support, matching after bounds."""
    if direction not in ("iid", "orthogonal", "disjoint") or count % 8 or size < 8:
        raise ValueError("Choose a supported direction in blocks of eight")
    moves, blocks = [], []
    for _ in range(count // 8):
        axes = np.sort(rng.choice(len(base), size, replace=False))
        if direction == "disjoint":
            supports = np.sort(rng.choice(len(base), (8, size), replace=False), axis=1)
        else:
            supports = np.broadcast_to(axes, (8, size))
        prior = base[supports].astype(np.int16)
        unit = scale[supports]
        gains = rng.uniform(.8, 1.2, size=(8, size))
        iid = rng.choice((-1, 1), size=(8, size))
        rows = rng.choice(size, 8, replace=False)
        columns = rng.permutation(size)
        flip = rng.choice((-1, 1), size)
        signs = walsh(size)[rows][:, columns] * flip if direction == "orthogonal" else iid
        # At a boundary only one sign permits a nonzero move. Keep that axis.
        signs = np.where(prior == 0, 1, np.where(prior == 15, -1, signs))
        cap = np.where(signs > 0, 15 - prior, prior)

        def amplitude(level):
            return np.minimum(cap, np.maximum(1, np.rint(level * gains))).astype(np.int16)

        low, high = np.zeros((8, 1)), np.full((8, 1), 20.)
        for _ in range(13):
            mid = (low + high) / 2
            smaller = np.linalg.norm(amplitude(mid) * unit, axis=1)[:, None] < target
            low, high = np.where(smaller, mid, low), np.where(smaller, high, mid)
        left, right = amplitude(low), amplitude(high)
        left_gap = np.abs(np.linalg.norm(left * unit, axis=1) - target)
        right_gap = np.abs(np.linalg.norm(right * unit, axis=1) - target)
        signed = np.where(left_gap[:, None] <= right_gap[:, None], left, right) * signs
        actual = signed * unit
        norm = np.linalg.norm(actual, axis=1)
        normalized = actual / norm[:, None]
        cosines = np.zeros(28) if direction == "disjoint" else (normalized @ normalized.T)[np.triu_indices(8, 1)]
        blocks.append({"mean_abs_cosine": float(np.abs(cosines).mean()),
                       "max_abs_cosine": float(np.abs(cosines).max())})
        for support, old, change, l2 in zip(supports, prior, signed, norm, strict=True):
            moves.append((support, (old + change).astype(np.int8), float(l2)))
    # Reject a pool that could count the same move twice.
    keys = {(axes.tobytes(), codes.tobytes()) for axes, codes, _ in moves}
    if len(keys) != count:
        raise ValueError("Duplicate matched candidates on a shared support")
    return moves, blocks
