"""One independent FP32 diagnostic for each rejected candidate family."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run import methods
from experiments.E533.run import config, dataset_set, engine, evaluate
from lowbit_learning.direct_feedback import MatrixFeedback
from lowbit_learning.quantization import Codes


class ContinuousCodes(Codes):
    """Keep clipping and matched initialization, but remove code rounding."""

    def apply(self, gradients, rate, *, prefix="", mode="sr", threshold=4):
        for name, value in gradients.items():
            key = prefix + name
            self.q[key] = (self.q[key] - rate * value.detach() / self.scales[key]).clamp(*self.bounds)


def high_precision_field(model, gradients, rows):
    for name, x in rows.items():
        q = model.codes.q[name]
        scale, center = model.codes.scales[name], model.codes.centers.get(name, 0.)
        a = x.square().mean(0)
        b = (q * scale + center) * a - model.rate * gradients[name]
        count = x.shape[0]
        if name in model.fields:
            prior_n, prior_a, prior_b = model.fields[name]
            fraction = count / (prior_n + count)
            count += prior_n
            a, b = prior_a.lerp(a, fraction), prior_b.lerp(b, fraction)
        if model.method == "A-accumulate":
            model.fields[name] = count, a, b
        target = (b / a.clamp_min(1e-10) - center) / scale
        model.codes.q[name] = (q + torch.where(a > 1e-10, (target - q).clamp(-1, 1), 0.)).clamp(*model.codes.bounds)
    model.codes.apply({key: value for key, value in gradients.items() if key not in rows}, model.rate)


def compare(arm, cfg):
    task, seed = "D4", cfg["plan"]["pilot_seed"]
    sets, tags = dataset_set(task, cfg["learning"], cfg["ref"])
    batch_size = cfg["learning"]["batch_size"]
    method, rate, exp = arm["method"], arm["rates"][task], arm["experiment"]
    implementations = methods([exp]) if exp != "E537" else {}
    ordinary = engine(method, cfg, seed, rate, implementations)
    diagnostic = engine(method, cfg, seed, rate, implementations)
    diagnostic.codes.__class__ = ContinuousCodes
    diagnostic.codes.q = {key: value.float() for key, value in diagnostic.codes.q.items()}
    if exp == "E534" and isinstance(diagnostic, MatrixFeedback):
        diagnostic.update = lambda g, r: high_precision_field(diagnostic, g, r)
    random = np.random.default_rng(seed + 52520)
    reserved = np.random.default_rng(seed + 52588).choice(len(sets["train"]), batch_size, replace=False)
    allowed = np.setdiff1d(np.arange(len(sets["train"])), reserved)
    for _ in range(cfg["plan"]["pilot_steps"]):
        batch = sets["train"][random.choice(allowed, batch_size, replace=False)]
        ordinary.step(batch)
        diagnostic.step(batch)
    flags = tags["validation"]
    return {"method": method, "lr": rate, "task": task, "seed": seed, "steps": cfg["plan"]["pilot_steps"],
            "int4": evaluate(ordinary, sets["validation"], batch_size, flags),
            "fp32_clipped": evaluate(diagnostic, sets["validation"], batch_size, flags)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cfg = config()
    torch.set_num_threads(cfg["plan"]["threads"])
    screen = json.loads(args.gate.read_text())
    results = {}
    for eid in ("E534", "E535", "E536", "E537", "E538"):
        rows = [row for row in screen["records"] if row["experiment"] == eid and not row["comparison_only"]]
        if not any(row["eligible"] for row in rows):
            arm = min(rows, key=lambda row: row["tasks"]["D4"]["median"]["nll"])
            if eid == "E537":
                # For round/counter use the matched continuous BP signal only.
                arm = next(row for row in rows if row["method"] == "D-SR")
            results[eid] = compare(arm, cfg)
    with args.output.open("x") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
