"""Probe alignment of long-distance and other D3 training gradients."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E533.run import dataset_set
from experiments.E542.run import settings
from experiments.E545.run import precision_config
from experiments.E553.run import AdaptiveCounter
from lowbit_learning.lm.runner import write_json


def align(model, tokens, long_mask):
    params = model.codes.decode(gradients=True)
    logits = model.codes.logits(tokens[:, :-1], params)
    losses = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction="none")
    a = torch.autograd.grad(losses[long_mask].sum() / losses.numel(), tuple(params.values()), retain_graph=True)
    b = torch.autograd.grad(losses[~long_mask].sum() / losses.numel(), tuple(params.values()))
    dot = sum(v.flatten().dot(w.flatten()) for v, w in zip(a, b, strict=True))
    norm_a = sum(v.square().sum() for v in a).sqrt()
    norm_b = sum(v.square().sum() for v in b).sqrt()
    opposition = sum((v * w < 0).count_nonzero() for v, w in zip(a, b, strict=True))
    jointly_active = sum(((v != 0) & (w != 0)).count_nonzero() for v, w in zip(a, b, strict=True))
    return {"cosine": float(dot / (norm_a * norm_b).clamp_min(1e-30)),
            "norm_long": float(norm_a), "norm_other": float(norm_b),
            "opposing_fraction_of_joint": float(opposition / jointly_active.clamp_min(1)),
            "long_tokens": int(long_mask.sum()), "other_tokens": int((~long_mask).sum())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    args = cli.parse_args()
    root = Path(__file__).resolve().parents[2]
    plan = json.loads((root / "configs/experiments/E557.json").read_text())["interference"]
    torch.set_num_threads(2)
    cfg = precision_config(settings("E553"), 4)
    sets, tags = dataset_set("D3", cfg["learning"], cfg["ref"])
    train = sets["train"]
    flags = tags["train"][:, 1:, 0] >= 4
    rng = np.random.default_rng(plan["batch_seed"])
    batches = [rng.choice(len(train), cfg["learning"]["batch_size"], replace=False).tolist()
               for _ in range(plan["batches"])]
    rows = []
    for p in sorted((args.runs / "E556").glob("*/summary.json")):
        q = json.loads(p.read_text())
        if (q["task"], q["method"], q["lr"], q["step"]) != ("D3", "D-counter-rms", 0.2, 2048):
            continue
        model = AdaptiveCounter(cfg, q["seed"], 0.2, "D-counter-rms")
        state = torch.load(p.parent / "checkpoint.pt", weights_only=False, map_location="cpu")
        model.load_state_dict(state["model"])
        rows.append({"seed": q["seed"], "reference": p.parent.name,
                     "batches": [align(model, train[i], torch.from_numpy(flags[i])) for i in batches]})
    if sorted(row["seed"] for row in rows) != [13, 14, 15]:
        raise ValueError("The three E556 D3 checkpoints are required")
    passes = [row["seed"] for row in rows if sum(m["cosine"] <= plan["cosine_threshold"] for m in row["batches"])
              >= plan["minimum_batches"]]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-interference-" + uuid4().hex[:8]
    folder = args.runs / "E557" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    stats = {"run_id": run_id, "plan": plan, "batch_rows": batches, "rows": rows, "passing_seeds": passes,
             "signal_interference_detected": len(passes) >= plan["minimum_seeds"]}
    write_json(folder / "result.json", stats)
    print(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    main()
