from itertools import product

import numpy as np
import torch

from landscape.baseline import evaluate
from landscape.spectra import analyze


def shuffle_targets(data, seed):
    generator = torch.Generator().manual_seed(seed)
    shuffled = data.clone()
    for row, target in zip(shuffled, data[:, 1:], strict=True):
        row[1:] = target[torch.randperm(target.numel(), generator=generator)]
    if not torch.equal(data[:, :1], shuffled[:, :1]) or not torch.equal(
        data[:, 1:].sort(dim=1).values, shuffled[:, 1:].sort(dim=1).values
    ):
        raise RuntimeError("Shuffle changed the first symbol or target counts")
    return shuffled


def data_stats(data, vocab):
    previous = data[:, :-1].flatten()
    targets = data[:, 1:].flatten()
    transitions = torch.bincount(previous * vocab + targets, minlength=vocab**2)
    transitions = transitions.reshape(vocab, vocab).numpy()
    rows, columns = transitions.nonzero()
    counts = transitions[rows, columns]
    probabilities = counts / transitions.sum(axis=1)[rows]
    return {
        "conditional_entropy_bits": float(-np.sum(counts * np.log2(probabilities)) / len(targets)),
        "periodic_transition_fraction": (targets == (previous + 1) % vocab).float().mean().item(),
        "target_counts": torch.bincount(targets, minlength=vocab).tolist(),
        "sequences": len(data),
    }


def cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.sum(left * right) / denominator) if denominator else None


def shape_similarity(left, right):
    left, right = left - left.mean(), right - right.mean()
    left_power, right_power = np.abs(np.fft.fft2(left)) ** 2, np.abs(np.fft.fft2(right)) ** 2
    left_power[0, 0] = right_power[0, 0] = 0
    return {"loss_pearson": cosine(left, right), "non_dc_power_cosine": cosine(left_power, right_power)}


def grid_stats(grid, anchor):
    result = analyze(grid, anchor)
    for basis in ("dft", "dct"):
        result[f"{basis}_low_nrmse"] = (
            result[f"{basis}_low_rmse"] / result["std"] if result["std"] else None
        )
    return result


def measure_section(model, discrete, axes, datasets, batch_size, smoke):
    codes = [discrete.codes[name][index].item() for name, index in axes]
    lower, upper = discrete.minimum, discrete.maximum
    starts = [max(lower, min(code - 1, upper - 2)) if smoke else lower for code in codes]
    width = 3 if smoke else upper - lower + 1
    states = [list(range(start, start + width)) for start in starts]
    anchor = [code - start for code, start in zip(codes, starts, strict=True)]
    labels = list(datasets)
    grids = np.empty((len(labels), width, width), dtype=np.float64)
    for (i, first), (j, second) in product(enumerate(states[0]), enumerate(states[1])):
        changes = [(name, index, code) for (name, index), code in zip(axes, (first, second), strict=True)]
        with discrete.applied(changes):
            grids[:, i, j] = [evaluate(model, datasets[key], batch_size) for key in labels]
    if not np.isfinite(grids).all():
        raise RuntimeError("Non-finite loss on a grid point")

    surfaces = dict(zip(labels, grids, strict=True))
    d1 = (surfaces["d1_a"] + surfaces["d1_b"]) / 2
    stats = {"d1": grid_stats(d1, anchor), "d0": {}}
    similarity = {"within_d1": shape_similarity(surfaces["d1_a"], surfaces["d1_b"]), "cross_rule": {}}
    for key in (name.removesuffix("_a") for name in labels if name.startswith("d0_") and name.endswith("_a")):
        a, b = surfaces[f"{key}_a"], surfaces[f"{key}_b"]
        stats["d0"][key] = grid_stats((a + b) / 2, anchor)
        similarity["cross_rule"][key] = {
            "d1_a_to_d0_b": shape_similarity(surfaces["d1_a"], b),
            "d1_b_to_d0_a": shape_similarity(surfaces["d1_b"], a),
        }
    return states, anchor, surfaces, stats, similarity
