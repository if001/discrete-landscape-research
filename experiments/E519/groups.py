"""Preserve the mean NLL while learning separate rule and other loss differences."""

from time import perf_counter

import numpy as np
import torch

from experiments.E516.run import group_values
from experiments.E517.run import candidate_pool
from landscape.energy_proposals import choose
from landscape.joint_surface import JointSurface, Observation


def rule_mask(batch, task):
    if task == "D3":
        targets = batch[:, 1:]
        return (targets >= 4) & (targets < 8)
    keys = batch[:, 1:-1]
    mask = torch.zeros_like(batch[:, 1:], dtype=torch.bool)
    mask[:, 1:] = (batch[:, :-2] == 17) & ((keys == 20) | (keys == 21))
    return mask


class GroupedSurface:
    def __init__(self, axes):
        self.fields = (JointSurface(axes, additive_width=12.), JointSurface(axes, additive_width=4.))
        self.damping = self.fields[0].damping
        self.changed_rows = set()
        self.weights = np.array([.5, .5])

    @property
    def values(self):
        return self.fields[0].values

    def rows(self, axes):
        return self.weights[0] * self.fields[0].values[axes] + self.weights[1] * self.fields[1].values[axes]

    def predict_delta(self, base, axes, codes):
        return float(self.weights @ [part.predict_delta(base, axes, codes) for part in self.fields])

    def observe(self, base, axes, codes, delta, group):
        if group:
            labels = delta
        else:
            labels = np.repeat(float(self.weights @ delta), 2)
        errors = np.zeros(2)
        for i, (part, label) in enumerate(zip(self.fields, labels, strict=True)):
            if not group or self.weights[i] > 0:
                errors[i] = part.update(Observation(base, axes, codes, label))
        self.changed_rows.update(map(int, axes))
        return float(self.weights @ errors)

    def bytes(self):
        return sum(part.bytes() for part in self.fields) + self.weights.nbytes

    def state_dict(self):
        return {f"{i}-{k}": v for i, field in enumerate(self.fields) for k, v in field.state_dict().items()} | {
            "weights": self.weights.copy()}

    def load_state_dict(self, raw):
        self.weights = raw["weights"].copy()
        for i, field in enumerate(self.fields):
            key_prefix = f"{i}-"
            field.load_state_dict({key.removeprefix(key_prefix): value for key, value in raw.items()
                                   if key.startswith(key_prefix)})


@torch.no_grad()
def group_step(task, state, surface, method, batch, rng, settings):
    base = state.current.astype(np.int8)
    mask = rule_mask(batch, task)
    model = state.integer.model
    group_base, weights = group_values(model(batch[:, :-1]), batch, mask, False)
    surface.weights = weights
    anchor = float(weights @ group_base)
    p = perf_counter()
    pool = candidate_pool(surface, base, settings["pool_size"], rng, rng)
    prediction = np.asarray([surface.predict_delta(base, a, q) for a, q in pool])
    chosen = choose(prediction, 4, "gibbs", rng)
    proposal_seconds = perf_counter() - p
    observations = []
    for i in chosen:
        axes, codes = pool[i]
        state.set(axes, codes)
        try:
            candidate, candidate_weights = group_values(model(batch[:, :-1]), batch, mask, False)
        finally:
            state.set(axes, base[axes])
        delta = candidate - group_base
        actual = float(weights @ candidate)
        p = perf_counter()
        error = surface.observe(base, axes, codes, delta, group=method == "pooled-group-widths")
        observations.append({"axes": axes.tolist(), "codes": codes.tolist(), "old_codes": base[axes].tolist(),
                             "loss": actual, "delta_error": error, "group_delta": delta.tolist(),
                             "group_weights": candidate_weights.tolist(), "predicted_delta": float(prediction[i]),
                             "proposal_seconds": proposal_seconds / len(chosen), "fit_seconds": perf_counter() - p,
                             "axis_distance": int(np.abs(codes - base[axes]).astype(np.int64).sum())})
    best = min(observations, key=lambda item: item["loss"])
    accepted = best["axes"] if best["loss"] < anchor else []
    if accepted:
        state.set(accepted, best["codes"], accepted=True)
    state.refresh(surface, updated=accepted)
    surface.changed_rows.clear()
    return {"anchor": anchor, "loss": min(anchor, best["loss"]), "forwards": 5, "backwards": 0,
            "accepted_axes": accepted, "candidates": observations, "replay_seconds": 0.}
