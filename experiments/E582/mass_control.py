"""Fit one P15 intensity to fixed-signal displacement and run that control once."""

import argparse
from functools import partial
from pathlib import Path

import torch

from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E580.run import aligned, configuration, launch_case, record
from experiments.E582.run import frozen_signal
from lowbit_learning.discrete_rules import finite_transition
from lowbit_learning.lm.phase19 import MatchedDiscreteLearner
from lowbit_learning.lm.runner import write_json
from lowbit_learning.state_transition import transition


@torch.no_grad()
def calibrate(signal, code, contributions, rule, *, repeats=16, steps=256):
    probabilities = signal.repeat(repeats)
    start = code.repeat(repeats)
    rng = torch.Generator().manual_seed(219582)
    draws = torch.rand(steps, probabilities.numel(), generator=rng)
    signs = probabilities.sign()
    weights = contributions.repeat(repeats)

    def displacement(multiplier, use_history):
        q = start.clone()
        state = torch.full_like(q, 13 if use_history and rule == "history" else 0)
        generator = torch.Generator().manual_seed(9582)
        cutoffs = (probabilities.abs() * multiplier).clamp_max(1)
        totals = torch.zeros_like(q, dtype=torch.int32)
        for draw in draws:
            ev = ((draw < cutoffs) * signs).to(torch.int8)
            if use_history:
                after, _ = finite_transition(q, state, ev, 16, (-128,112), rule)
            else:
                after = transition(q, ev.float(), generator, (-128,112), "counter", state, 4, width=16)
            totals.add_((after.to(torch.int16)-q).abs())
            q = after
        return torch.dot(totals.double(), weights).item() / repeats

    target = displacement(1., True)
    if not target:
        raise ValueError("Frozen replay had no movement to match")
    low, high = .25, 4.
    points = {v: displacement(v, False) for v in (low, 1., high)}
    for _ in range(9):
        middle = (low + high) / 2
        points[middle] = displacement(middle, False)
        if points[middle] < target:
            low = middle
        else:
            high = middle
    selected = min(points, key=lambda v: (abs(points[v] - target), abs(v-1.)))
    return {"target_weighted_real_l1": target, "p15_weighted_real_l1_at_original_strength": points[1.],
            "p15_weighted_real_l1_at_matched_strength": points[selected], "coordinates": signal.numel(),
            "repeats": repeats, "steps": steps, "multiplier": selected,
            "frozen_replay_points": points}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.stage, args.device = "main", "cuda"
    plan = read(ROOT / "configs/experiments/E582.json")
    sel = read(args.selection)
    arm = sel["selected"]
    if not arm:
        write_json(args.output, {"tested": False})
        return
    vector = sel["vector_condition"]
    signal, code, contributions = frozen_signal(args, sel["rows"]["R0"], vector, plan, 64, all_matrices=True)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        fit = calibrate(signal, code, contributions, plan["rules"][arm])
    finally:
        torch.set_num_threads(threads)
    source, cfg = configuration("E582", "R-mass", plan["updates"], plan["seed"])
    cfg["phase19"].update(vector=vector, fitted_multiplier=fit["multiplier"])
    factory = partial(MatchedDiscreteLearner, vector_rate=.0003 if vector=="B" else None,
                      warmup=cfg["train"]["warmup_updates"])
    run = record(launch_case(args, "E582", source, cfg, "D-counter-rms", plan["seed"],
                             plan["rate"]*fit["multiplier"], factory))
    aligned([sel["rows"]["R0"], sel["rows"][arm], run])
    write_json(args.output, {"tested": True, "calibration": fit, "candidate": arm,
                             "candidate_gain": run["done"]["curve"][-1]["nll"] -
                                               sel["rows"][arm]["done"]["curve"][-1]["nll"],
                             "rows": {"mass_control": run}})


if __name__ == "__main__":
    main()
