import argparse
import copy
import gzip
import itertools
import json
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.E501 import run as old
from landscape.full_surface import FullSurface
from landscape.learning import IntegerState, Quantized, datasets_for
from landscape.panels import write_json, sha256


class MutableCodes:
    def __init__(self, integer):
        self.integer = integer
        low, high = integer.bounds
        self.levels = high - low + 1
        codes = np.concatenate([integer.codes[name].numpy().ravel() for name in integer.names])
        self.current = codes.astype(np.int16) - low
        self.cached_loss = None
        self.best_gain = np.zeros(len(self.current), dtype=np.float32)
        self.best_code = self.current.copy()

    @torch.no_grad()
    def set(self, axes, codes, accepted=False):
        axes, codes = np.asarray(axes), np.asarray(codes)
        slots = np.searchsorted(self.integer.ends, axes, side="right")
        for slot in np.unique(slots):
            name = self.integer.names[slot]
            use = slots == slot
            offset = self.integer.ends[slot - 1] if slot else 0
            indices = torch.from_numpy(axes[use] - offset)
            replacement = torch.from_numpy((codes[use].astype(np.int16) + self.integer.bounds[0]).astype(np.int8))
            self.integer.codes[name].view(-1)[indices] = replacement
            parameter = self.integer.params[name]
            weight = replacement.to(parameter.dtype) * self.integer.scales[name]
            if name in self.integer.centers:
                weight += self.integer.centers[name]
            parameter.view(-1)[indices] = weight
        if accepted:
            self.current[axes] = codes

    def evaluate(self, batch, move):
        axes, codes = move
        self.set(axes, codes)
        try:
            return float(old.token_loss(self.integer.model, batch).item())
        finally:
            self.set(axes, self.current[axes])

    def refresh(self, surface, updated=()):
        items = surface.changed_rows.union(updated)
        if not items:
            return
        indices = np.fromiter(items, dtype=np.intp)
        block = surface.values[indices]
        best = block.argmin(axis=1)
        self.best_gain[indices] = block[np.arange(len(indices)), best] - block[np.arange(len(indices)),
                                                                                self.current[indices]]
        self.best_code[indices] = best


def random_move(origin, count, rng, paired, levels=16):
    if paired and count > 1:
        half = rng.choice(len(origin)//2, count//2, replace=False) * 2
        axes = np.sort(np.concatenate((half, half + 1)))
    else:
        axes = np.sort(rng.choice(len(origin), count, replace=False))
    if len(axes) != count:
        raise ValueError("Paired proposals require an even update size")
    codes = (origin[axes] + rng.integers(1, levels, len(axes))) % levels
    return axes, codes.astype(np.int16)


def guided(state, count, rng, used, global_scope):
    origin = state.current
    if global_scope:
        best = np.argpartition(state.best_gain, count - 1)[:count]
    else:
        local = rng.choice(len(origin), min(len(origin), count * 8), replace=False)
        best = local[np.argsort(state.best_gain[local], kind="stable")[:count]]
    best = np.sort(best[state.best_gain[best] < -1e-9])
    proposal = best, state.best_code[best]
    if not len(best) or (tuple(best), tuple(proposal[1])) in used:
        proposal = random_move(origin, count, rng, False, state.levels)
    return proposal


def landscape_step(state, surface, count, batch, rng, replay_rng, settings, persistent, fixed):
    origin = state.current
    if surface is not None and not persistent:
        touched = list(surface.changed_rows)
        surface.reset()
        state.best_gain[touched] = 0
    anchor = state.cached_loss if fixed and state.cached_loss is not None else float(
        old.token_loss(state.integer.model, batch).item()
    )
    forwards = 4 + int(not fixed or state.cached_loss is None)
    sample = []
    used = set()
    for index in range(4):
        start = perf_counter()
        if surface is not None and index >= 2:
            state.refresh(surface)
            move = guided(state, count, rng, used, global_scope=index == 3)
        else:
            move = random_move(origin, count, rng, paired=index == 1 and count % 2 == 0, levels=state.levels)
        axes, codes = move
        used.add((tuple(axes), tuple(codes)))
        proposal_seconds = perf_counter() - start
        y = state.evaluate(batch, move)
        start = perf_counter()
        error = surface.observe(origin, axes, codes, y - anchor) if surface is not None else None
        sample.append({"axes": axes.tolist(), "old_codes": origin[axes].tolist(), "codes": codes.tolist(),
                       "loss": y, "delta_error": error, "proposal_seconds": proposal_seconds,
                       "fit_seconds": perf_counter() - start})
    start_replay = perf_counter()
    if persistent:
        surface.replay(replay_rng, settings["replay"])
    replay_seconds = perf_counter() - start_replay
    best = min(sample, key=lambda row: row["loss"])
    if best["loss"] < anchor:
        state.set(best["axes"], best["codes"], accepted=True)
        accepted = best["axes"]
    else:
        accepted = []
    if surface is not None:
        state.refresh(surface, updated=accepted)
        if persistent:
            surface.changed_rows.clear()
    if fixed:
        state.cached_loss = min(anchor, best["loss"])
    return {"anchor": anchor, "loss": min(anchor, best["loss"]), "forwards": forwards,
            "backwards": 0, "accepted_axes": accepted, "candidates": sample, "replay_seconds": replay_seconds}


def components(method, integer, config):
    if method in ("fp32", "qat", "random", "coordinate", "rbf"):
        return None, None, None
    number = int(method[-3:] if method.endswith("128") else method[-2:] if method[-2:].isdigit() else method[-1])
    mutable = MutableCodes(integer)
    surface = None if method.startswith("uniform") else FullSurface(
        len(mutable.current), 4.0 if method.startswith("width4") else config["width"],
        config["rate"], config["damping"], config["pair_weight"] if method.startswith("pairs") else 0.0
    )
    return mutable, surface, number


def build_arm(method, initial, scales, centers, config, reference):
    if not centers or method == "fp32":
        return old.arm(method, initial, scales, config, reference, "cpu")
    model = copy.deepcopy(initial)
    low, high = config["int4_bounds"]
    codes = {name: ((p.detach() - centers.get(name, 0.0)) / scales[name]).round().clamp(low, high).to(torch.int8)
             for name, p in model.named_parameters() if name in scales}
    integer = IntegerState(model, codes, scales, (low, high), centers)
    if method != "qat":
        return model, integer, None
    qat = Quantized(model, scales, (low, high), centers)
    return qat, integer, torch.optim.AdamW(qat.parameters(), lr=reference["learning_rate"])


def assess_codes(method, initial, state, scales, centers, bounds, data, batch_size):
    replica = copy.deepcopy(initial)
    if not centers or method == "fp32":
        return old.observe_snapshot(method, replica, state, scales, bounds, data, batch_size)
    integer = IntegerState(replica, state, scales, bounds, centers)
    return old.metrics(integer.model, data, batch_size)


def train_case(plan, config, reference, initial, scales, centers, data, method, kind, mode, seed, limit, directory):
    directory.mkdir(parents=True)
    model, integer, optimizer = build_arm(method, initial, scales, centers, config, reference)
    bounds = config["int4_bounds"]
    mutable, surface, count = components(method, integer, plan)
    fixed = mode == "fixed"
    time_trial = mode == "clock"
    persistent = surface is not None and not method.startswith("reset")
    batch_size = config["batch_size"]
    batch_tokens = batch_size * (data["train"].shape[1] - 1)
    torch_gen = torch.Generator().manual_seed(config["data_seed"] + 100 + seed)
    probe_gen = torch.Generator().manual_seed(config["data_seed"] + 200 + seed)
    axis_rng = np.random.default_rng(seed + 50201)
    policy_rng = np.random.default_rng(seed + 50301)
    replay_rng = np.random.default_rng(seed + 50501)
    probe_rng = np.random.default_rng(seed + 50502)
    fixed_indices = torch.randperm(len(data["train"]), generator=probe_gen)[:plan["probe_size"]]
    fixed_batch = data["train"][fixed_indices]
    args = method, model, integer
    selected = selected_state = None
    elapsed = 0.0
    forwards = backwards = steps = changed = accepted = probe_forwards = 0
    examined = set()
    updated = set()
    validation = []
    curve_checks = []
    clock_checks = [0.25, 0.5, 0.75]
    checkpoint_set = set(plan["checkpoints"]) | {limit}
    forward_limits = plan["forward_budgets"]
    overflow = None

    def assess(state, labels=()):
        nonlocal selected, selected_state, probe_forwards
        if validation and validation[-1]["step"] == steps:
            validation[-1]["forward_caps"].extend(labels)
            return
        scores = assess_codes(method, initial, state, scales, centers, bounds, data["validation"], batch_size)
        row = {"step": steps, "forwards": forwards, "backwards": backwards, "presented_tokens": steps * batch_tokens,
               "forward_tokens": forwards * batch_tokens, "elapsed": elapsed, "unique_examined": len(examined),
               "unique_changed": len(updated), "changes": changed, "accepted": accepted, "forward_caps": list(labels),
               "surface_bytes": surface.bytes() if surface is not None else None, **scores}
        validation.append(row)
        if selected is None or scores["nll"] < selected["nll"]:
            selected, selected_state = row, state
        if not time_trial and surface is not None and steps in checkpoint_set:
            anchor_loss = float(old.token_loss(model, fixed_batch).item())
            probe_forwards += 1
            for _ in range(4):
                axes, codes = random_move(mutable.current, count, probe_rng, False)
                previous, pairs = surface.terms(mutable.current, axes, codes)
                predicted = surface.predict(axes, previous, codes, pairs)
                measured = mutable.evaluate(fixed_batch, (axes, codes)) - anchor_loss
                probe_forwards += 1
                curve_checks.append({"step": steps, "axes": axes.tolist(), "codes": codes.tolist(),
                                     "predicted_delta": predicted, "actual_delta": measured})

    current_state = old.snapshot(*args)
    assess(current_state)
    with gzip.open(directory / "observations.jsonl.gz", "xt", compresslevel=3) as trace:
        while steps < limit and (not time_trial or elapsed < plan["clock_seconds"]):
            start = perf_counter()
            batch = fixed_batch if fixed else data["train"][torch.randint(len(data["train"]), (batch_size,),
                                                                            generator=torch_gen)]
            if mutable is None:
                result = old.train_step(method, model, integer, optimizer, batch, axis_rng, policy_rng, config)
            else:
                result = landscape_step(mutable, surface, count, batch, policy_rng, replay_rng, plan, persistent, fixed)
            duration = perf_counter() - start
            if time_trial and elapsed + duration > plan["clock_seconds"]:
                overflow = {"seconds": duration, "forwards": result["forwards"], "backwards": result["backwards"]}
                break
            elapsed += duration
            forwards += result["forwards"]
            backwards += result["backwards"]
            steps += 1
            if mutable is not None:
                examined.update(axis for candidate in result["candidates"] for axis in candidate["axes"])
                axes = result["accepted_axes"]
                changed += len(axes)
                updated.update(axes)
                accepted += bool(axes)
            elif method in ("random", "coordinate", "rbf"):
                examined.update(map(tuple, result["locations"]))
                if result["accepted"]:
                    anchor = result["candidates"][0]["codes"]
                    best = min(result["candidates"], key=lambda candidate: candidate["loss"])["codes"]
                    updated.update(tuple(axis) for axis, start_code, end_code in zip(result["locations"], anchor,
                                                                                   best, strict=True)
                                   if start_code != end_code)
                    changed += result["changed"]
                    accepted += result["accepted"]
            trace.write(json.dumps({"step": steps, "elapsed": elapsed, **result}, allow_nan=False) + "\n")
            if time_trial:
                current_state = old.snapshot(*args)
                if clock_checks and elapsed >= clock_checks[0] * plan["clock_seconds"]:
                    assess(current_state)
                    while clock_checks and elapsed >= clock_checks[0] * plan["clock_seconds"]:
                        clock_checks.pop(0)
            else:
                cost_next = 4 if fixed and mutable is not None else result["forwards"]
                labels = [cap for cap in forward_limits if forwards <= cap < forwards + cost_next]
                if steps in checkpoint_set or labels:
                    assess(old.snapshot(*args), labels)
    if time_trial:
        assess(current_state)
    checkpoint = directory / ("selected-fp32.pt" if method == "fp32" else "selected-int4.pt")
    torch.save(selected_state, checkpoint)
    if not time_trial:
        resume = {"step": steps, "forwards": forwards, "backwards": backwards,
                  "state": old.snapshot(*args), "torch_rng": torch_gen.get_state(),
                  "axis_rng": axis_rng.bit_generator.state, "policy_rng": policy_rng.bit_generator.state,
                  "replay_rng": replay_rng.bit_generator.state,
                  "surface": torch.from_numpy(surface.values) if surface is not None else None}
        if surface is not None:
            resume["pair_tables"] = {i: torch.from_numpy(table) for i, table in surface.pairs.items()}
            resume["history_size"] = len(surface.history)
        if mutable is not None:
            resume["anchor_loss"] = mutable.cached_loss
        if optimizer is not None:
            resume["optimizer"] = optimizer.state_dict()
            resume["forward_model"] = model.state_dict()
        torch.save(resume, directory / "end-state.pt")
    test = assess_codes(method, initial, selected_state, scales, centers, bounds, data["test"], batch_size)
    return {"dataset": kind, "mode": mode, "method": method, "seed": seed, "validation": validation,
            "fixed_indices": fixed_indices.tolist(), "fixed_delta_checks": curve_checks,
            "probe_forwards": probe_forwards, "training_forwards": forwards, "training_backwards": backwards,
            "overflow": overflow, "selected": selected, "test": test, "checkpoint_sha256": sha256(checkpoint.read_bytes())}


def run(config, plan, reference, args, root):
    torch.manual_seed(0)
    calibration = old.Decoder(**reference["model"])
    scales = old.DiscreteWeights(calibration, *config["int4_bounds"]).scales
    centers = {}
    if args.all_parameters:
        for name, parameter in calibration.named_parameters():
            if name not in scales:
                is_norm_weight = name.endswith("weight") and parameter.ndim == 1
                scales[name] = 1.0 / 32 if is_norm_weight else 1.0 / 64
                centers[name] = 1.0 if is_norm_weight else 0.0
    data = {kind: datasets_for(kind, config, reference) for kind in config["datasets"]}
    write_json(root / "lattice.json", {"scales": scales, "bounds": config["int4_bounds"], "centers": centers})
    outputs = []
    for seed in config["seeds"]:
        torch.manual_seed(seed)
        initial = old.Decoder(**reference["model"])
        fixed_params = {name: p.detach().clone() for name, p in initial.named_parameters() if name not in scales}
        torch.save(fixed_params, root / f"seed-{seed}-fixed.pt")
        for kind, mode, method in itertools.product(data, args.modes, args.methods):
            directory = root / kind / mode / f"seed-{seed}" / method
            result = train_case(plan, config, reference, initial, scales, centers, data[kind], method, kind, mode, seed,
                                args.steps, directory)
            write_json(directory / "result.json", result)
            outputs.append(result)
            print(f"Completed {kind} {mode} seed {seed} {method}", flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--all-parameters", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--modes", nargs="+", choices=("fixed", "minibatch", "clock"), default=["fixed", "minibatch"])
    args = parser.parse_args()
    plan = json.loads((ROOT / "configs/experiments/E505.json").read_text())
    config = json.loads((ROOT / plan["e501_config"]).read_text())
    reference = json.loads((ROOT / config["reference_config"]).read_text())
    args.steps = args.steps or (plan["pilot_steps"] if args.pilot else plan["main_steps"])
    args.methods = args.methods or (plan["pilot_methods"] if args.pilot else plan["main_methods"])
    if args.smoke:
        config.update(seeds=[0], datasets=["D1"])
        args.steps = 4
        args.methods = ["qat", "rbf", "uniform32", "persistent2", "reset32", "persistent128", "pairs32"]
        args.modes = ["fixed", "minibatch"]
        plan["forward_budgets"] = [15]
    elif args.pilot:
        config.update(seeds=[0])
    if args.seeds is not None:
        config["seeds"] = args.seeds
    if plan["probe_size"] != config["batch_size"]:
        raise ValueError("Fixed and changing batches must have the same number of tokens")
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    now = datetime.now(timezone.utc)
    root = args.output_root / "E505" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    write_json(root / "config.json", {"experiment": plan, "e501": config, "reference": reference,
                                      "methods": args.methods, "steps": args.steps, "modes": args.modes,
                                      "all_parameters": args.all_parameters})
    meta = {"status": "running", "smoke": args.smoke, "pilot": args.pilot, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__, "device": "cpu"}
    write_json(root / "metadata.json", meta)
    start = perf_counter()
    try:
        rows = run(config, plan, reference, args, root)
        write_json(root / "summary.json", {"results": rows, "elapsed_seconds": perf_counter() - start,
                                           "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        meta["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(root / "metadata.json", meta)
    print(root.resolve())


if __name__ == "__main__":
    main()
