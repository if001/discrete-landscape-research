"""Matched integer proposal policies with counted observation directions."""

from time import perf_counter

import numpy as np


def bounded_move(origin, axes, displacement, levels):
    proposed = np.clip(origin[axes].astype(np.int32) + displacement, 0, levels-1).astype(np.int16)
    keep = proposed != origin[axes]
    return axes[keep], proposed[keep]


def direction_summary(origin, moves):
    indices = np.unique(np.concatenate([axes for axes, _ in moves]))
    matrix = np.zeros((len(moves), len(indices)), dtype=float)
    for i, (axes, proposal) in enumerate(moves):
        matrix[i, np.searchsorted(indices, axes)] = proposal - origin[axes]
    norm = np.linalg.norm(matrix, axis=1)
    row = matrix[norm > 0]
    if not len(row):
        return {"rank": 0, "effective_rank": 0., "condition": None}
    row = row / norm[norm>0, None]
    eigen = np.maximum(0., np.linalg.eigvalsh(row @ row.T))
    nonzero = eigen[eigen>1e-8]
    weight = nonzero/nonzero.sum()
    return {"rank": len(nonzero), "effective_rank": float(np.exp(-np.sum(weight*np.log(weight)))),
            "condition": float(np.sqrt(nonzero[-1]/nonzero[0]))}


def choose_axes(state, count, rng, kind):
    n = len(state.current)
    if kind not in {"coverage","error"}:
        return np.sort(rng.choice(n, count, replace=False))
    sampled = rng.choice(n, min(n, 8*count), replace=False)
    if kind == "coverage":
        order = np.argsort(state.visits[sampled], kind="stable")
    else:
        order = np.argsort(-state.residuals[sampled], kind="stable")
    return np.sort(sampled[order[:count]])


def policy_step(legacy, state, surface, method, batch, rng, replay_rng, settings):
    if method == "rbf":
        return legacy.landscape_step(state, surface, 128, batch, rng, replay_rng, settings, True, False)
    kind, size, budget = method.split("-")
    size, budget = int(size), int(budget)
    if not hasattr(state, "visits"):
        state.visits = np.zeros(len(state.current), dtype=np.int32)
        state.residuals = np.zeros(len(state.current), dtype=np.float32)
    origin = state.current
    anchor = float(legacy.old.token_loss(state.integer.model, batch))
    use_sign = kind in {"symmetric", "orthogonal", "direct"}
    axes = choose_axes(state, size, rng, "random")
    signs = rng.choice((-1, 1), size=size)
    magnitudes = rng.integers(1, 5, size=size)
    moves = []
    candidates = []
    goto = set()
    for i in range(budget):
        start = perf_counter()
        if use_sign and i<2:
            direction = signs if i==0 else (-signs if kind != "orthogonal" else signs * np.where(np.arange(size)%2, -1, 1))
            proposal = bounded_move(origin, axes, direction*magnitudes, state.levels)
        elif kind == "direct":
            plus, minus = candidates[:2]
            response = plus["loss"]-minus["loss"]
            denominator = plus["axis_distance"]+minus["axis_distance"]
            slope = response/denominator if denominator else 0.
            scale = 1 if i%2==0 else 2
            if slope:
                proposal = bounded_move(origin, axes, -np.sign(slope)*signs*scale*magnitudes, state.levels)
            else:
                proposal = legacy.random_move(origin, size, rng, False, state.levels)
        elif i<max(2, budget//2):
            picks = axes if i==0 else choose_axes(state, size, rng, kind)
            code = (origin[picks]+rng.integers(1,state.levels,size)) % state.levels
            proposal = picks, code
        else:
            state.refresh(surface)
            proposal = legacy.guided(state, size, rng, goto, global_scope=i==budget-1)
        selected, code = proposal
        if not len(selected):
            proposal = legacy.random_move(origin, size, rng, False, state.levels)
            selected, code = proposal
        goto.add((tuple(selected),tuple(code)))
        proposal_seconds = perf_counter()-start
        actual = state.evaluate(batch, proposal)
        start = perf_counter()
        error = surface.observe(origin, selected, code, actual-anchor) if surface is not None else None
        state.visits[selected] += 1
        if error is not None:
            state.residuals[selected] = .95*state.residuals[selected]+.05*abs(error)/np.sqrt(len(selected))
        candidates.append({"axes": selected.tolist(), "codes": code.tolist(), "old_codes": origin[selected].tolist(),
                           "loss": actual, "delta_error": error, "proposal_seconds": proposal_seconds,
                           "axis_distance": sum(abs(int(a)-int(b)) for a,b in zip(code,origin[selected],strict=True)),
                           "fit_seconds": perf_counter()-start})
        moves.append(proposal)
    direction = direction_summary(origin, moves[:max(2,budget//2)])
    start = perf_counter()
    if surface is not None:
        surface.replay(replay_rng,settings["replay"])
    replay_time = perf_counter()-start
    best = min(candidates,key=lambda row:row["loss"])
    accepted = []
    if best["loss"] < anchor:
        accepted = best["axes"]
        state.set(accepted,best["codes"],accepted=True)
    if surface is not None:
        state.refresh(surface,updated=accepted)
        surface.changed_rows.clear()
    return {"anchor": anchor, "loss": min(anchor,best["loss"]), "forwards": budget+1, "backwards": 0,
            "accepted_axes": accepted, "candidates": candidates, "replay_seconds": replay_time,
            "directions": direction}
