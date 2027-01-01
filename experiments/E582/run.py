"""Evaluate two one-byte transition states using the frozen P15 RMS input."""

import argparse
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E580.run import aligned, configuration, launch_case, record
from lowbit_learning.discrete_rules import finite_transition
from lowbit_learning.lm.data import BatchStream, Packs, batch_data
from lowbit_learning.lm.finite_learner import FiniteStateLearner
from lowbit_learning.lm.phase19 import MatchedDiscreteLearner
from lowbit_learning.strength import rms_displacement
from lowbit_learning.lm.runner import write_json
from lowbit_learning.state_transition import transition


def fixed_sequences():
    cases = {"same": [1]*12, "alternate": [1,-1]*6,
             "zero_gap": [1, 1]+[0]*12+[1,1],
             "reversal": [1,1,1,-1,-1,-1,-1],
             "sparse": [1,0,0,1,0,0,0,1,0,0,0,1]}
    rng = torch.Generator().manual_seed(582)
    cases["same_distribution"] = (torch.multinomial(torch.tensor([.16,.64,.2]), 128, True, generator=rng)-1).tolist()
    return {name: {rule: replay(seq, rule) for rule in ("p15","direction","history")}
            for name, seq in cases.items()}


def replay(sequence, rule):
    code = torch.zeros(1, dtype=torch.int8)
    state = torch.full_like(code, 13 if rule == "history" else 0)
    rng = torch.Generator().manual_seed(582)
    trajectory = []
    for item in sequence:
        evidence = torch.full_like(code, item)
        if rule == "p15":
            code = transition(code, evidence.float(), rng, (-128,112), "counter", state, 4, width=16)
        else:
            code, _ = finite_transition(code, state, evidence, 16, (-128,112), rule)
        trajectory.append(code.item())
    return trajectory


def frozen_signal(args, baseline, vector, plan, coordinates, *, all_matrices=False):
    """Extract a fixed RMS observation using the next training batch of a saved state."""
    metadata = baseline["config"]["config"]
    train = metadata["train"]
    data = stage_data(args.drive / "data" / metadata["data"]["version"], args.cache)
    packs = Packs(data)
    checkpoint = torch.load(baseline["done"]["final_checkpoint"], map_location="cpu", weights_only=True)
    device = torch.device(args.device)
    model = MatchedDiscreteLearner(metadata["model"], plan["seed"], "D-counter-rms", plan["rate"], device,
                                   finer_matrix_grid=True, minimum_code_rms=train["minimum_code_rms"],
                                   matrix_pulse=train["matrix_pulse"], counter_diagnostics=True,
                                   vector_rate=metadata["phase19"].get("vector_rate") if vector == "B" else None)
    model.restore(checkpoint["learner"])
    stream = BatchStream(packs.split("train"), plan["seed"], checkpoint["position"])
    x, y, count = batch_data(stream.take(train["batch_sequences"]), packs.manifest["eos"])
    weights = model.discrete_weights(gradients=True)
    micro = train["microbatch_sequences"]
    for a,b in zip(x.split(micro), y.split(micro), strict=True):
        logits = model.logits(a.to(device), weights)
        (F.cross_entropy(logits.flatten(0,1), b.to(device).flatten(), reduction="sum") / count).backward()
    pulse = train["matrix_pulse"]
    names = list(model.tensor_bounds) if all_matrices else ["embedding.weight"]
    samples, initial_codes, contributions = [], [], []
    for name in names:
        grad = weights[name].grad
        scale = model.scales[name]
        signal, _ = rms_displacement(grad, scale*pulse["signal_scale_multiplier"],
                                     plan["rate"], pulse["epsilon"])
        stride = max(1, signal.numel() // coordinates)
        sample = signal.detach().flatten()[::stride][:coordinates].cpu().clamp(-1,1)
        initial = model.codes.q[name].flatten()[::stride][:coordinates].cpu()
        samples.append(sample)
        initial_codes.append(initial)
        contributions.append(torch.full((sample.numel(),), scale*signal.numel()/sample.numel(),
                                        dtype=torch.float64))
    return torch.cat(samples), torch.cat(initial_codes), torch.cat(contributions)


def replay_checkpoint_signal(args, baseline, vector, plan):
    sample, initial, _ = frozen_signal(args, baseline, vector, plan, 96)
    rng = torch.Generator().manual_seed(6582)
    evidence = ((torch.rand(128, sample.numel(), generator=rng) < sample.abs()) *
                sample.sign()).to(torch.int8)
    diagnostics = {}
    for rule in ("p15","direction","history"):
        code = initial.clone()
        state = torch.full_like(code, 13 if rule == "history" else 0)
        total = moves = reversals = 0
        previous = torch.zeros_like(code)
        for ev in evidence:
            if rule == "p15":
                after = transition(code, ev.float(), rng, (-128,112), "counter", state, 4, width=16)
            else:
                after, _ = finite_transition(code, state, ev, 16, (-128,112), rule)
            delta = after.to(torch.int16)-code
            moved = delta != 0
            direction = delta.sign().to(torch.int8)
            reversals += int((moved & (direction == -previous)).count_nonzero())
            previous = torch.where(moved, direction, previous)
            moves += int(moved.count_nonzero())
            total += int(delta.abs().sum())
            code = after
        diagnostics[rule] = {"moves": moves, "reversals": reversals, "code_distance_l1": total}
    return {"source_checkpoint": baseline["done"]["final_checkpoint"], "coordinates": sample.numel(),
            "evidence_steps": len(evidence), "measurements": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "main"), required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(ROOT / "configs/experiments/E582.json")
    vector = read(args.selection)
    diagnosis = read(args.diagnosis)
    if vector["selected"] != diagnosis["vector_condition"]:
        raise ValueError("E580 and E581 disagree on the frozen vector condition")
    rows = {"R0": vector["rows"][vector["selected"]]}
    old_plan = read(ROOT / "configs/experiments/E580.json")
    traces = fixed_sequences()
    real_trace = replay_checkpoint_signal(args, rows["R0"], vector["selected"], plan)
    for arm, rule in plan["rules"].items():
        source, config = configuration("E582", arm, plan["updates"], plan["seed"])
        config["budget"]["smoke_updates"] = plan["smoke_updates"]
        config["phase19"].update(finite_rule=rule, vector=vector["selected"])
        factory = partial(FiniteStateLearner, rule=rule,
                          vector_rate=old_plan["vector_rate"] if vector["selected"] == "B" else None,
                          warmup=config["train"]["warmup_updates"])
        folder = launch_case(args, "E582", source, config, "D-counter-rms",
                             plan["seed"], plan["rate"], factory)
        rows[arm] = record(folder)
        ckpt = torch.load(rows[arm]["done"]["final_checkpoint"], map_location="cpu", weights_only=True)["learner"]
        expected = [name for name, q in ckpt["codes"].items() if q.ndim == 2]
        if "matrix_master" in ckpt or any(ckpt["codes"][k].dtype != torch.int8 or ckpt["counters"][k].dtype != torch.int8
                                         or ckpt["codes"][k].shape != ckpt["counters"][k].shape for k in expected):
            raise ValueError("The finite rule exceeded one byte of state per matrix element")
        rows[arm]["matrix_weight_and_state_bytes"] = sum(
            ckpt["codes"][k].numel() + ckpt["counters"][k].numel() for k in expected)
        del ckpt
    aligned(list(rows.values()))
    baseline = rows["R0"]["done"]["curve"][-1]["nll"]
    gains = {arm: baseline - rows[arm]["done"]["curve"][-1]["nll"] for arm in plan["rules"]}
    best = max(gains, key=gains.get)
    stable = gains[best] >= plan["minimum_gain"]
    write_json(args.output, {"rows": rows, "gains": gains, "selected": best if stable else None,
                             "vector_condition": vector["selected"], "fixed_sequences": traces, "checkpoint_signal": real_trace,
                             "signal_diagnosis": diagnosis["gains"]})


if __name__ == "__main__":
    main()
