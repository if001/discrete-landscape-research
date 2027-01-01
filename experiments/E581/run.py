"""Compare immediate rounding and P15 counters with matched AdamW signal generation."""

import argparse
from functools import partial
from pathlib import Path

import torch

from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E580.run import aligned, configuration, launch_case, record
from lowbit_learning.state_transition import transition
from lowbit_learning.lm.adam_signal import AdamSignalLearner
from lowbit_learning.lm.phase19 import MatchedDiscreteLearner
from lowbit_learning.lm.runner import write_json


def fixed_signal_sequence(sample):
    q, _, _, _, delta, clipped, _ = torch.tensor(sample["fixed_tensor_sample"], dtype=torch.float32)
    begin = q.to(torch.int8).repeat(64, 1)
    scale = sample["scale"]
    k, threshold = sample["width"], sample["threshold"]
    bounds = tuple(sample["bounds"])
    out = {}
    for mode in ("sr", "counter"):
        state = begin.clone()
        counter = torch.zeros_like(state)
        rng = torch.Generator().manual_seed(581)
        pulses, cancellations, total_wait = 0, 0, 0
        wait = torch.zeros_like(state, dtype=torch.int32)
        for sign in [1]*8 + [-1, 1]*8 + [-1]*8:
            wait.add_(1)
            signal = sign * (delta / scale if mode == "sr" else clipped * threshold / (scale*k))
            observed = {}
            result = transition(state, signal.expand_as(state), rng, bounds, mode,
                                counter if mode == "counter" else None, threshold,
                                observations=observed, width=k if mode == "counter" else 1)
            moved = result != state
            pulses += int(moved.count_nonzero())
            cancellations += int(observed.get("cancelled_count", 0))
            total_wait += int(wait[moved].sum())
            wait.masked_fill_(moved, 0)
            state = result
        offset = (state.to(torch.int16)-begin).double()*scale
        out[mode] = {"moves":pulses, "counter_cancellations":cancellations,
                     "mean_completed_wait":total_wait / pulses if pulses else None,
                     "mean_final_displacement_variance":offset.var(dim=0, unbiased=False).mean().item()}
    return out


def local_replay(row):
    """Compare both rules on the same state and post-update Adam moments."""
    diagnostics = read(Path(row["run"]) / "diagnostics.json")
    replay = []
    for point in diagnostics:
        sample = point["per_tensor"]["fixed_common_signal"]
        q, gradient, moment, variance, d, limited, w = torch.tensor(
            sample["fixed_tensor_sample"], dtype=torch.float64)
        scale = sample["scale"]
        low, high = sample["bounds"]
        k, threshold = sample["width"], sample["threshold"]
        step = point["step"]
        lr = sample["lr"]
        computed = -lr * (moment / (1 - .9**step) / ((variance / (1 - .999**step)).sqrt() + 1e-8) + .01*w)
        b = (q + d / scale).clamp(low, high)
        x = limited / (scale * k / threshold)
        c = (q + k*x.sign()).clamp(low, high)
        # At zero counter, an accepted one-count evidence changes the virtual state,
        # except for outward residuals at a boundary.
        outward = ((q == low) & (x < 0)) | ((q == high) & (x > 0))
        c_expected = torch.where(outward, 0., limited)
        b_expected = (b-q)*scale
        replay.append({"step": step, "coordinates": q.numel(),
                       "max_adam_delta_difference": (computed-d).abs().max().item(),
                       "common_b_expected_l1": b_expected.abs().sum().item(),
                       "common_c_virtual_expected_l1": c_expected.abs().sum().item(),
                       "moved_target_l1": (c-q).abs().sum().item()*scale,
                       "repeated_fixed_signal": fixed_signal_sequence(sample),
                       "interval": point["per_tensor"]["adam_signal_interval"]})
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "main"), required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(ROOT / "configs/experiments/E581.json")
    selected = read(args.selection)
    vector = "B" if selected["selected"] == "B" else "A"
    e580 = read(ROOT / "configs/experiments/E580.json")
    name = "E581"
    rows = {}

    def run(arm):
        source, config = configuration(name, arm, plan["updates"], plan["seed"])
        config["phase19"]["vector"] = vector
        config["budget"]["smoke_updates"] = plan["smoke_updates"]
        if arm == "R":
            factory = partial(MatchedDiscreteLearner, master_group="matrix",
                              vector_rate=plan["rate"], warmup=config["train"]["warmup_updates"])
        else:
            mode = {"B": "sr", "C": "counter", "B-clip": "sr-clipped"}[arm]
            factory = partial(AdamSignalLearner, transition_mode=mode,
                              vector_rate=e580["vector_rate"] if vector == "B" else None,
                              warmup=config["train"]["warmup_updates"])
        folder = launch_case(args, name, source, config, "D-counter-rms",
                             plan["seed"], plan["rate"], factory)
        return record(folder)

    for arm in ("B", "C"):
        rows[arm] = run(arm)
    rows["A"] = selected["rows"][vector]
    rows["R"] = selected["rows"]["QAT"] if vector == "B" else run("R")
    aligned(list(rows.values()))
    gains = {arm: rows["A"]["done"]["curve"][-1]["nll"] - row["done"]["curve"][-1]["nll"]
             for arm, row in rows.items() if arm != "A"}
    replay = {arm: local_replay(rows[arm]) for arm in ("B", "C")}
    highest = max(point["interval"]["lost_l1_fraction"] for point in replay["C"])
    reason = (highest >= plan["clip_l1_threshold"] and
              gains["B"] - gains["C"] >= plan["material_nll_difference"])
    if args.stage == "main" and reason:
        rows["B-clip"] = run("B-clip")
        aligned(list(rows.values()))
        gains["B-clip"] = rows["A"]["done"]["curve"][-1]["nll"] - rows["B-clip"]["done"]["curve"][-1]["nll"]
        replay["B-clip"] = local_replay(rows["B-clip"])
    write_json(args.output, {"vector_condition": vector, "rows": rows, "gains": gains,
                             "common_fixed_proposals": replay, "max_c_clipped_l1_fraction": highest,
                             "clip_control_gate": reason})


if __name__ == "__main__":
    main()
