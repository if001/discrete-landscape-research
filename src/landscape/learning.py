from contextlib import contextmanager
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from landscape.block_search import rbf_candidates
from landscape.panels import three_codes


def datasets_for(kind, config, reference):
    model = reference["model"]
    sizes = reference["data"]
    generator = torch.Generator().manual_seed(config["data_seed"])
    vocab, context = model["vocab"], model["context"]
    datasets = {}
    if kind == "D1":
        permutation = torch.randperm(vocab, generator=generator)
        phases = (permutation[:-8], permutation[-8:-4], permutation[-4:])
        for split, support in zip(("train", "validation", "test"), phases, strict=True):
            starts = support[torch.arange(sizes[split]) % len(support)]
            starts = starts[torch.randperm(len(starts), generator=generator)]
            datasets[split] = (starts[:, None] + torch.arange(context + 1)) % vocab
    elif kind == "D2":
        for split in ("train", "validation", "test"):
            starts = torch.randint(vocab, (sizes[split], 1), generator=generator)
            rare = torch.rand((sizes[split], context), generator=generator) < config["d2_rare_probability"]
            offsets = torch.cat((torch.zeros_like(starts), (1 + 2 * rare).cumsum(dim=1)), dim=1)
            datasets[split] = (starts + offsets) % vocab
    else:
        raise ValueError(f"Unknown dataset: {kind}")
    seen = set()
    for sequences in datasets.values():
        unique = {tuple(row) for row in sequences.tolist()}
        if not seen.isdisjoint(unique):
            raise RuntimeError("Training and assessment sequences overlap")
        seen.update(unique)
    return datasets


class Quantized(nn.Module):
    """Dequantized forward with a projected floating master for QAT only."""

    def __init__(self, model, scales, bounds, centers=None):
        super().__init__()
        self.model = model
        self.scales = scales
        self.bounds = bounds
        self.centers = centers or {}
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in scales)

    def forward(self, inputs):
        low, high = self.bounds
        replacements = {}
        for name, param in self.model.named_parameters():
            if name in self.scales:
                scale = self.scales[name]
                center = self.centers.get(name, 0.0)
                rounded = ((param - center) / scale).round().clamp(low, high) * scale + center if center else (
                    (param / scale).round().clamp(low, high) * scale
                )
                replacements[name] = rounded.detach() + (param - param.detach())
        return functional_call(self.model, replacements, (inputs,), strict=False)

    @torch.no_grad()
    def project(self):
        low, high = self.bounds
        for name, param in self.model.named_parameters():
            if name in self.scales:
                scale = self.scales[name]
                center = self.centers.get(name, 0.0)
                param.clamp_(low * scale + center, high * scale + center)

    @torch.no_grad()
    def codes(self):
        low, high = self.bounds
        return {name: ((p - self.centers.get(name, 0.0)) / self.scales[name]).round().clamp(low, high).to(torch.int8)
                for name, p in self.model.named_parameters() if name in self.scales}


class IntegerState:
    """Retain integer weights and an FP32 forward representation, without a master update."""

    def __init__(self, model, codes, scales, bounds, centers=None):
        self.model = model
        self.model.requires_grad_(False)
        self.model.eval()
        self.codes = {name: codes[name].clone() for name in scales}
        self.scales = scales
        self.bounds = bounds
        self.centers = centers or {}
        self.params = {name: param for name, param in model.named_parameters() if name in scales}
        self.names = list(self.params)
        self.ends = np.cumsum([self.params[name].numel() for name in self.names])
        with torch.no_grad():
            for name, param in self.params.items():
                param.copy_(self.codes[name].to(param.dtype) * scales[name])
                if name in self.centers:
                    param.add_(self.centers[name])

    def location(self, index):
        slot = int(np.searchsorted(self.ends, index, side="right"))
        start = self.ends[slot - 1] if slot else 0
        name = self.names[slot]
        return name, int(index - start)

    def code(self, location):
        name, index = location
        return int(self.codes[name].view(-1)[index].item())

    @torch.no_grad()
    def commit(self, locations, values):
        if any(not self.bounds[0] <= value <= self.bounds[1] for value in values):
            raise ValueError("Code outside fixed lattice")
        for (name, index), code in zip(locations, values, strict=True):
            self.codes[name].view(-1)[index] = code
            param = self.params[name]
            value = self.codes[name].view(-1)[index].to(param.dtype) * self.scales[name]
            param.view(-1)[index] = value + self.centers[name] if name in self.centers else value

    @contextmanager
    @torch.no_grad()
    def patch(self, locations, values):
        original = [self.code(location) for location in locations]
        self.commit(locations, values)
        try:
            yield
        finally:
            self.commit(locations, original)


def sample_subspace(state, rng):
    return tuple(state.location(i) for i in rng.choice(state.ends[-1], 2, replace=False))


def discrete_step(state, batch, method, locations, rng, config, *, audit=False):
    anchor = tuple(state.code(location) for location in locations)
    axes = [three_codes(code, state.bounds) for code in anchor]
    states = list(product(*axes))
    budget = len(states) if method == "oracle" else config["candidates_per_step"]
    if not 3 <= budget <= len(states):
        raise ValueError("Candidate budget must fit the subspace")
    chosen = [anchor]
    for axis, choices in enumerate(axes):
        proposal = list(anchor)
        proposal[axis] = int(rng.choice([v for v in choices if v != proposal[axis]]))
        chosen.append(tuple(proposal))
    def evaluate(point):
        with state.patch(locations, point):
            logits = state.model(batch[:, :-1])
            return float(F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1)).item())

    values = []
    proposals = []
    initial = len(chosen)
    for i in range(budget):
        if i >= initial:
            unseen = [point for point in states if point not in chosen]
            if method == "rbf":
                predictions = rbf_candidates(chosen, np.asarray(values), unseen, config["rbf_length"], config["rbf_ridge"])
                point = unseen[int(predictions.argmin())]
                if audit:
                    proposals.append(point)
            elif method == "oracle":
                point = unseen[0]
            else:
                if method == "coordinate":
                    best = chosen[int(np.argmin(values))]
                    near = [p for p in unseen if sum(x != y for x, y in zip(p, best, strict=True)) == 1]
                    unseen = near or unseen
                point = unseen[int(rng.integers(len(unseen)))]
            chosen.append(point)
        values.append(evaluate(chosen[i]))
    best = int(np.argmin(values))
    diagnostics = {}
    if audit:
        grid = dict(zip(chosen, values, strict=True))
        missing = [point for point in states if point not in grid]
        grid.update((point, evaluate(point)) for point in missing)
        optimum = min(grid.values())
        diagnostics["oracle_audit"] = {
            "extra_forwards": len(missing),
            "oracle_loss": optimum,
            "chosen_loss_gap": values[best] - optimum,
            "proposal_ranks": [1 + sum(loss < grid[point] for loss in grid.values()) for point in proposals],
        }
    if values[best] < values[0]:
        state.commit(locations, chosen[best])
        changed = sum(a != b for a, b in zip(anchor, chosen[best], strict=True))
    else:
        changed = 0
    return {
        "loss": values[best],
        "baseline": values[0],
        "changed": changed,
        "accepted": int(changed > 0),
        "forwards": len(chosen),
        "backwards": 0,
        "candidates": [{"codes": list(p), "loss": v} for p, v in zip(chosen, values, strict=True)],
        "locations": locations,
        **diagnostics,
    }
