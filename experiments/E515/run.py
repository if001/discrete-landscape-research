"""Separate landscape persistence, replay, width and staged growth."""

import argparse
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from experiments.E514.run import metrics, write_json
from landscape.field_observations import MultiScaleField
from landscape.joint_surface import Observation
from landscape.learning import datasets_for


def move(base, rng, count):
    axes = np.sort(rng.choice(len(base), count, replace=False))
    old = base[axes]
    increment = rng.choice([-4, -2, 2, 4], count)
    codes = np.clip(old + increment, 0, 15).astype(np.int8)
    unchanged = codes == old
    codes[unchanged] = old[unchanged] + np.where(old[unchanged] < 15, 1, -1)
    return axes, codes


def measure(state, batch, relevant, base, changes):
    shifted = state.current[relevant] != base
    axes_to_restore = relevant[shifted]
    original = state.current[axes_to_restore].copy()
    if len(axes_to_restore):
        state.set(axes_to_restore, base[shifted], accepted=True)
    try:
        with torch.no_grad():
            anchor = float(legacy.old.token_loss(state.integer.model, batch))
        return [Observation(base, axes, codes, state.evaluate(batch, (relevant[axes], codes)) - anchor)
                for axes, codes in changes]
    finally:
        if len(axes_to_restore):
            state.set(axes_to_restore, original, accepted=True)


def collect(state, sequences, config, budget, regime, rng):
    dimension = config["fixed_dimension"]
    relevant = np.sort(rng.choice(len(state.current), dimension, replace=False))
    base = state.current[relevant].astype(np.int8)
    train_count = config["validation_batch_size"]
    train_idx = rng.choice(len(sequences), train_count, replace=False)
    available = np.setdiff1d(np.arange(len(sequences)), train_idx)
    validation_idx = rng.choice(available, train_count, replace=False)
    fixed = sequences[train_idx]
    probe_batch = sequences[validation_idx] if regime == "minibatch" else fixed
    available = np.setdiff1d(available, validation_idx)
    rounds = []
    batch_indices = []
    forwards = 0
    for round_index in range(config["rounds"]):
        widths = (1, min(8, dimension), min(32, dimension))
        hold = [move(base, rng, widths[i % len(widths)]) for i in range(config["probes"])]
        reserved = {(tuple(axes), tuple(codes)) for axes, codes in hold}
        checks = measure(state, probe_batch, relevant, base, hold)
        forwards += len(hold) + 1
        observed = []
        for _ in range(budget // (config["rounds"] * 4)):
            indices = rng.choice(available, train_count, replace=False) if regime == "minibatch" else train_idx
            batch_indices.append(indices)
            batch = sequences[indices]
            proposals = []
            for count in (2, 4, 8, 16):
                proposal = move(base, rng, count)
                while (tuple(proposal[0]), tuple(proposal[1])) in reserved:
                    proposal = move(base, rng, count)
                proposals.append(proposal)
            observed.extend(measure(state, batch, relevant, base, proposals))
            forwards += 5
        rounds.append((observed, checks))
        next_axes, next_codes = move(base, rng, min(8, dimension))
        base = base.copy()
        base[next_axes] = next_codes
    state.set(relevant, state.current[relevant])
    return rounds, forwards, relevant, train_idx, validation_idx, np.stack(batch_indices)


def predict(field, records):
    return np.asarray([field.predict_delta(row.base, row.axes, row.codes) for row in records])


def active_widths(schedule, observed, budget, alternatives):
    if schedule in ("fixed", "mixed"):
        return list(range(alternatives))
    boundary = min(2, 3 * observed // budget)
    return list(range(boundary + 1)) if schedule == "staged" else [boundary]


def replay_bytes(history):
    bases = {id(row.base): row.base.nbytes for row in history}
    return sum(bases.values()) + sum(row.axes.nbytes + row.codes.nbytes + 8 for row in history)


def effect_by_distance(records, before, after, observation):
    offsets = []
    for row, left, right in zip(records, before, after, strict=True):
        candidate, measured = row.base.copy(), observation.base.copy()
        candidate[row.axes] = row.codes
        measured[observation.axes] = observation.codes
        distance = np.linalg.norm((candidate - measured).astype(float)) / 7.5
        offsets.append((float(distance), float(right - left)))
    order = sorted(offsets)
    return {key: {"distance": float(np.mean([x[0] for x in part])),
                  "absolute_change": float(np.mean([abs(x[1]) for x in part])),
                  "signed_change": float(np.mean([x[1] for x in part]))}
            for key, part in zip(("near", "middle", "far"), np.array_split(order, 3), strict=True)}


def offline(config, rounds, budget, identity):
    distances = [np.linalg.norm(row.codes.astype(float) - row.base[row.axes]) / 7.5 for row in rounds[0][0][:8]]
    d0 = float(np.median(distances))
    alternatives = {
        "additive": ("fixed", ()),
        "narrow": ("fixed", (d0 * .5,)),
        "medium": ("fixed", (d0,)),
        "wide": ("fixed", (d0 * 2.,)),
        "mixed": ("mixed", (d0 * 2., d0, d0 * .5)),
        "staged": ("staged", (d0 * 2., d0, d0 * .5)),
        "replaced": ("replaced", (d0 * 2., d0, d0 * .5)),
    }
    rows = []
    cases = [(name, "persist") for name in alternatives] + [
        (name, retention) for name in ("additive", "medium") for retention in ("reset", "replay")]
    for name, retention in cases:
        schedule, widths = alternatives[name]
        dim = len(rounds[0][0][0].base)
        def new_field():
            return MultiScaleField(dim, widths, config["partial_state_budget"],
                                   rate=config["rate"], damping_ratio=config["damping_ratio"])
        field = new_field()
        history = []
        rng = np.random.default_rng(identity["seed"] + 51500)
        observed = 0
        replays = 0
        update_time = 0.
        for round_index, (observations, checks) in enumerate(rounds):
            if retention == "reset" and round_index:
                field = new_field()
            distance_effect = None
            component_effect = None
            for row_index, row in enumerate(observations):
                field.activate(active_widths(schedule, observed, budget, len(widths)))
                diagnostic = row_index == len(observations) - 1
                previous = predict(field, checks) if diagnostic else None
                t = perf_counter()
                _, effects = field.update(row)
                if retention == "replay":
                    history.append(row)
                    if (row_index + 1) % 4 == 0:
                        for sample in rng.integers(len(history), size=config["replay_draws"]):
                            field.update(history[sample])
                            replays += 1
                update_time += perf_counter() - t
                observed += 1
                if diagnostic:
                    distance_effect = effect_by_distance(checks, previous, predict(field, checks), row)
                    component_effect = effects
            current = predict(field, checks)
            first = rounds[0][1]
            past = predict(field, first)
            rows.append({**identity, "budget": budget, "round": round_index + 1, "observations": observed,
                         "method": name, "retention": retention, "replay_observations": replays,
                         "widths": widths, "state_bytes": field.bytes() + replay_bytes(history),
                         "update_seconds": update_time, "distance_effect": distance_effect,
                         "component_effect": component_effect, "past_mae": metrics(past, np.array([r.delta for r in first]))["mae"],
                         **metrics(current, np.array([r.delta for r in checks]))})
    return rows


def live(config, integer, sequences, validation, steps, seed, checkpoint_dir):
    rng_data = np.random.default_rng(seed + 51580)
    batches = [sequences[rng_data.choice(len(sequences), config["validation_batch_size"], replace=False)] for _ in range(steps)]
    results = []
    for method in ("additive", "medium"):
        state = legacy.MutableCodes(integer)
        relevant = np.arange(len(state.current))
        baseline = state.current.copy()
        rng = np.random.default_rng(seed + 51590)
        calibration = np.random.default_rng(seed + 51590)
        first_pool = [move(baseline, calibration, 128) for _ in range(8)]
        width = float(np.median([np.linalg.norm(codes - baseline[axes]) / 7.5 for axes, codes in first_pool]))
        history, forwards = [], 0
        field = MultiScaleField(len(relevant), () if method == "additive" else (width,),
                               config["all_state_budget"], rate=config["rate"], damping_ratio=config["damping_ratio"])
        field.activate(range(len(field.widths)))
        start = perf_counter()
        for batch in batches:
            base = state.current.astype(np.int8)
            candidates = [move(base, rng, min(128, len(base))) for _ in range(8)]
            order = np.argsort([field.predict_delta(base, axes, codes) for axes, codes in candidates], kind="stable")
            offered = [candidates[i] for i in [0, *[int(i) for i in order if i != 0][:3]]]
            observed = measure(state, batch, relevant, base, offered)
            forwards += 1 + len(observed)
            for row in observed:
                field.update(row)
            winner = min(observed, key=lambda row: row.delta)
            if winner.delta < 0:
                state.set(winner.axes, winner.codes, accepted=True)
            history.append({"delta": winner.delta, "accepted": winner.delta < 0, "axes": winner.axes.tolist(),
                            "codes": winner.codes.tolist(), "candidates": [{"axes": r.axes.tolist(), "codes": r.codes.tolist(),
                                                                           "delta": r.delta} for r in observed]})
        elapsed = perf_counter() - start
        scores = legacy.old.metrics(integer.model, validation, config["validation_batch_size"])
        torch.save({"codes": {k: v.clone() for k, v in integer.codes.items()}, "field": field.state_dict(),
                    "rng": rng.bit_generator.state, "forwards": forwards}, checkpoint_dir / f"{method}.pt")
        progress = {"method": method, "steps": steps, "forwards": forwards, "state_bytes": field.bytes(),
                    "seconds": elapsed, "accepted": sum(r["accepted"] for r in history), "history": history,
                    "validation": scores, "widths": field.widths}
        results.append(progress)
        state.set(relevant, baseline, accepted=True)
    return results


def pack_rounds(rounds, axes, train_idx, validation_idx, batch_indices, path):
    rows = {key: [] for key in ("base", "round", "held", "axes", "codes", "offsets", "delta")}
    rows["offsets"].append(0)
    for r, groups in enumerate(rounds):
        rows["base"].append(groups[0][0].base)
        for held, records in enumerate(groups):
            for obs in records:
                rows["round"].append(r)
                rows["held"].append(held)
                rows["axes"].extend(obs.axes)
                rows["codes"].extend(obs.codes)
                rows["offsets"].append(len(rows["axes"]))
                rows["delta"].append(obs.delta)
    np.savez_compressed(path, mapping=axes, train_indices=train_idx, validation_indices=validation_idx,
                        observed_batch_indices=batch_indices, **rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--output-root", type=Path, default=ROOT / "runs")
    args = p.parse_args()
    config = json.loads((ROOT / "configs/experiments/E515.json").read_text())
    ref = json.loads((ROOT / config["reference"]).read_text())
    learning = json.loads((ROOT / config["learning"]).read_text())
    seeds = args.seeds or ([config["pilot_seed"]] if args.pilot or args.smoke else config["seeds"])
    budgets = [16] if args.smoke else [128] if args.pilot else config["observation_budgets"]
    stages = ["D1"] if args.smoke else config["datasets"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    scales = legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]), *learning["int4_bounds"]).scales
    datasets = {kind: datasets_for(kind, learning, ref) for kind in stages}
    now = datetime.now(timezone.utc)
    out = args.output_root / "E515" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out / "config.json", {"config": config, "reference": ref, "learning": learning, "seeds": seeds,
                                     "budgets": budgets, "pilot": args.pilot, "smoke": args.smoke})
    meta = {"status": "running", "commit": subprocess.check_output(["git", "rev-parse", "HEAD"],cwd=ROOT,text=True).strip(),
            "device": "cpu", "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
            "started_at": now.isoformat()}
    write_json(out / "metadata.json", meta)
    rows, live_rows = [], []
    try:
        for seed, name in itertools.product(seeds, stages):
            torch.manual_seed(seed)
            initial = legacy.old.Decoder(**ref["model"])
            _, integer, _ = legacy.build_arm("rbf", initial, scales, {}, learning, ref)
            data = datasets[name]["train"]
            for budget, regime in itertools.product(budgets, ("fixed", "minibatch")):
                rng = np.random.default_rng([seed, int(name[-1]), budget])
                records, forwards, axes, train_idx, validation_idx, batches = collect(
                    legacy.MutableCodes(integer), data, config, budget, regime, rng)
                pack_rounds(records, axes, train_idx, validation_idx, batches, out / f"{name}-s{seed}-{budget}-{regime}.npz")
                rows.extend(offline(config, records, budget, {"seed": seed, "dataset": name, "regime": regime,
                                                               "diagnostic_forwards": forwards}))
                print(f"Completed {name} seed {seed} {budget} {regime}", flush=True)
            if args.pilot or args.smoke:
                checkpoints = out / f"{name}-s{seed}-live"
                checkpoints.mkdir()
                for result in live(config, integer, data, datasets[name]["validation"],
                                   2 if args.smoke else config["pilot_steps"], seed, checkpoints):
                    live_rows.append({"dataset": name, "seed": seed, **result})
            write_json(out / "summary.json", {"offline": rows, "live": live_rows})
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        meta.update(ended_at=datetime.now(timezone.utc).isoformat(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write_json(out / "metadata.json", meta)
    print(out.resolve())


if __name__ == "__main__":
    main()
