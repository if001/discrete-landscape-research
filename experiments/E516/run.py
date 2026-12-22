"""Ablate observation directions, exact partial evaluations and group losses."""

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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from experiments.E514.run import metrics, write_json
from experiments.E515.run import move
from landscape.context_data import generate
from landscape.joint_surface import JointSurface, Observation, directions
from landscape.learning import datasets_for
from landscape.observation_policy import bounded_move, direction_summary
from landscape.partial_forward import FinalProjectionCache


def forward_loss(model, tokens):
    with torch.no_grad():
        return float(legacy.old.token_loss(model, tokens))


def direction_moves(name, base, count, rng, mode):
    if name.startswith("uniform"):
        num = int(name.removeprefix("uniform"))
        return [move(base, rng, num) for _ in range(count)]
    num = 256
    common = rng.choice(len(base), num, replace=False)
    magnitudes = rng.integers(1, 5, num)
    signs = rng.choice([-1, 1], num)
    result = []
    for i in range(count):
        if name == "mixed256" and i % 2 == 0:
            result.append(move(base, rng, num))
        else:
            if name == "orthogonal256":
                pattern = signs * np.fromiter(((-1)**((i & j).bit_count()) for j in range(num)), dtype=int)
            else:
                pattern = np.sign(mode[common, i % mode.shape[1]])
            result.append(bounded_move(base, common, pattern * magnitudes, 16))
    return result


def eval_directions(initial, scales, learning, ref, data, config, seed, smoke, validation):
    results = []
    n = sum(initial.get_parameter(name).numel() for name in scales)
    pilot_steps = 2 if smoke else config["direction_steps"]
    batch_rng = np.random.default_rng(seed + 51601)
    batches = [data[batch_rng.choice(len(data), learning["batch_size"], replace=False)] for _ in range(pilot_steps)]
    probe = data[batch_rng.choice(len(data), learning["batch_size"], replace=False)]
    mode = directions(n, 8, np.random.default_rng(seed + 51680))
    procedures = ["uniform128", "orthogonal256"] if smoke else config["directions"]
    budgets = [4] if smoke else config["direction_candidates"]
    for method, budget, online in itertools.product(procedures, budgets, (False, True)):
        _, integer, _ = legacy.build_arm("rbf", initial, scales, {}, learning, ref)
        state = legacy.MutableCodes(integer)
        surface = JointSurface(n)
        rng = np.random.default_rng(seed + 51600)
        scaler = np.concatenate([np.full(integer.codes[name].numel(), scales[name]) for name in integer.names])
        steps = []
        start = perf_counter()
        for batch in batches:
            base = state.current.astype(np.int8)
            anchor = forward_loss(integer.model, batch)
            moves = direction_moves(method, base, budget, rng, mode)
            observed = []
            for axes, codes in moves:
                codes = codes.astype(np.int8)
                actual = state.evaluate(batch, (axes, codes)) - anchor
                surface.update(Observation(base, axes, codes, actual))
                observed.append((axes, codes, actual))
            best = min(observed, key=lambda row: row[2])
            if online and best[2] < 0:
                state.set(best[0], best[1], accepted=True)
            direction = direction_summary(base, moves)
            steps.append({**direction, "best_delta": best[2], "changed_axes": float(np.mean([len(x[0]) for x in moves])),
                          "displacement": float(np.mean([np.sum(np.abs(base[axes] - codes) * scaler[axes])
                                                         for axes, codes in moves])),
                          "clip_fraction": None if method.startswith("uniform") else 1 - sum(len(x[0]) for x in moves)/(256*budget),
                          "observations": [{"axes": axes.tolist(), "codes": codes.tolist(), "delta": delta}
                                           for axes, codes, delta in observed]})
        elapsed = perf_counter() - start
        last = state.current.astype(np.int8)
        probe_moves = [move(last, np.random.default_rng(seed + 51750 + i), 128) for i in range(8 if smoke else 32)]
        anchor = forward_loss(integer.model, probe)
        observed = np.asarray([state.evaluate(probe, x) - anchor for x in probe_moves])
        estimates = np.asarray([surface.predict_delta(last, *x) for x in probe_moves])
        results.append({"method": method, "candidates": budget, "online": online,
                        "train_forwards": pilot_steps * (1 + budget), "probe_forwards": 1 + len(probe_moves),
                        "validation": legacy.old.metrics(integer.model, validation, learning["batch_size"]),
                        "state_bytes": surface.bytes(), "seconds": elapsed, "steps": steps, **metrics(estimates, observed)})
    return results


def exact_partial(integer, batch, config, seed, smoke):
    state = legacy.MutableCodes(integer)
    index = integer.names.index("output.weight")
    begin = int(integer.ends[index-1]) if index else 0
    size = integer.params["output.weight"].shape[1]
    output = state.current[begin:integer.ends[index]].astype(np.int8)
    rng = np.random.default_rng(seed + 51603)
    count = 4 if smoke else max(config["partial_candidates"])
    changes = [move(output, rng, 32) for _ in range(max(count, 384) + 16)]
    prepared = [(torch.from_numpy(a // size), torch.from_numpy(a % size),
                 torch.from_numpy((q - output[a]).astype(np.float32)) * float(integer.scales["output.weight"]))
                for a, q in changes]
    results = []
    for limit in ([count] if smoke else config["partial_candidates"]):
        t = perf_counter()
        cache = FinalProjectionCache(integer.model, batch, integer.model.output)
        actual = np.asarray([cache.loss(*args) for args in prepared[:limit]])
        partial_time = perf_counter() - t
        t = perf_counter()
        anchor = forward_loss(integer.model, batch)
        expected = np.asarray([state.evaluate(batch, (begin + a, q)) for a, q in changes[:limit]])
        full_time = perf_counter() - t
        error = float(np.max(np.abs(expected - actual)))
        tolerance = config["tolerance_nll"]
        assert error <= tolerance
        differences = expected[:, None] - expected
        separation = np.abs(differences) > 2 * tolerance
        consistent = (np.sign(differences) == np.sign(actual[:, None] - actual))
        correct = float(np.mean(consistent[separation])) if separation.any() else 1.
        certain = np.abs(expected - anchor) > tolerance
        accept = np.array_equal(expected[certain] < anchor, actual[certain] < anchor)
        assert correct == 1 and accept
        results.append({"candidates": limit, "exact_candidates": limit, "partial_model_forwards": 1,
                        "full_model_forwards": limit + 1, "max_nll_error": error,
                        "ranking_agreement": correct, "acceptance_agreement": accept,
                        "partial_seconds": partial_time, "full_seconds": full_time,
                        "observed_nll": expected.tolist(), "partial_nll": actual.tolist()})
    t = perf_counter()
    anchor = forward_loss(integer.model, batch)
    full_scores = []
    for axes, codes in changes[:-16]:
        full_scores.append(state.evaluate(batch, (begin + axes, codes)))
        if perf_counter() - t >= config["time_budget_seconds"]:
            full_scores.pop()
            break
    full_time = perf_counter() - t
    t = perf_counter()
    cache = FinalProjectionCache(integer.model, batch, integer.model.output)
    partial_scores = []
    for args in prepared[:-16]:
        partial_scores.append(cache.loss(*args))
        if perf_counter() - t >= config["time_budget_seconds"]:
            partial_scores.pop()
            break
    partial_time = perf_counter() - t
    held_actual = np.asarray([cache.loss(*args) - anchor for args in prepared[-16:]])
    timed = {}
    for name, values, elapsed in (("partial", partial_scores, partial_time), ("full", full_scores, full_time)):
        model = JointSurface(len(output))
        for (axes, codes), loss in zip(changes, values):
            model.update(Observation(output, axes, codes, loss - anchor))
        estimated = np.asarray([model.predict_delta(output, *change) for change in changes[-16:]])
        timed[name] = {"logical_candidates": len(values), "full_model_forwards": 1 if name == "partial" else 1 + len(values),
                       "seconds_with_overrun": elapsed, "best_delta": min(values) - anchor if values else None,
                       **metrics(estimated, held_actual)}
    return {"matched_candidates": results, "matched_seconds": timed,
            "held_diagnostic_partial_candidates": len(held_actual), "candidate_pool_cap": len(prepared) - 16}


def group_mask(kind, tokens, tags):
    if kind == "D1":
        return tokens[:, 1:] < 16
    if kind == "D2":
        return ((tokens[:, 1:] - tokens[:, :-1]) % 32) == 3
    return torch.from_numpy(tags[:, 1:, 0] > 0)


def group_values(logits, tokens, mask, equal):
    losses = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1), reduction="none")
    parts = [losses[~mask.flatten()], losses[mask.flatten()]]
    if equal:
        size = min(map(len, parts))
        parts = [part[:size] for part in parts]
    weights = np.asarray([len(part) for part in parts], dtype=float)
    if not weights.sum():
        raise ValueError("No observations in either token group")
    means = np.asarray([float(part.mean()) if len(part) else 0. for part in parts])
    return means, weights / weights.sum()


@torch.no_grad()
def group_panel(integer, data, tags, kind, config, learning, seed, smoke, equal, variable):
    state = legacy.MutableCodes(integer)
    rng = np.random.default_rng(seed + 51604)
    axes_full = np.sort(rng.choice(len(state.current), config["target_axes"], replace=False))
    base = state.current[axes_full].astype(np.int8)
    probe = rng.choice(len(data), learning["batch_size"], replace=False)
    available = np.setdiff1d(np.arange(len(data)), probe)
    if equal:
        sampling_mask = group_mask(kind, data, tags)
        available = available[sampling_mask[available].any(1).numpy() & (~sampling_mask[available]).any(1).numpy()]
    train = rng.choice(available, learning["batch_size"], replace=False)
    hold = [move(base, rng, min(16, len(base))) for _ in range(8 if smoke else config["group_probes"])]
    reserved = {(tuple(a), tuple(q)) for a, q in hold}
    fields = {
        "S0": ([JointSurface(len(base))], False),
        "S1-identical": ([JointSurface(len(base)), JointSurface(len(base))], True),
        "S0-widths": ([JointSurface(len(base), additive_width=12.), JointSurface(len(base), additive_width=4.)], False),
        "S1-widths": ([JointSurface(len(base), additive_width=12.), JointSurface(len(base), additive_width=4.)], True),
    }
    observation_count = 8 if smoke else config["group_observations"]
    saved = []
    forwards = 0

    def score(batch_idx, candidate):
        tokens = data[batch_idx]
        mask = group_mask(kind, tokens, tags[batch_idx] if tags is not None else None)
        if equal and (not mask.any() or mask.all()):
            raise ValueError("Balanced condition requires both groups")
        if candidate is not None:
            features, codes = candidate
            changed_axes = axes_full[features]
            state.set(changed_axes, codes)
        try:
            return group_values(integer.model(tokens[:, :-1]), tokens, mask, equal)
        finally:
            if candidate is not None:
                state.set(changed_axes, state.current[changed_axes])

    for i in range(observation_count):
        if i % 4 == 0:
            batch = rng.choice(available, learning["batch_size"], replace=False) if variable else train
            anchor, weights = score(batch, None)
            forwards += 1
        candidate = move(base, rng, min(16, len(base)))
        while (tuple(candidate[0]), tuple(candidate[1])) in reserved:
            candidate = move(base, rng, min(16, len(base)))
        value, actual_weights = score(batch, candidate)
        np.testing.assert_array_equal(weights, actual_weights)
        differences = value - anchor
        overall = float(weights @ differences)
        forwards += 1
        for fields_for_run, grouped in fields.values():
            for g, field in enumerate(fields_for_run):
                if not grouped or weights[g] > 0:
                    field.update(Observation(base, *candidate, differences[g] if grouped else overall))
        saved.append({"axes": candidate[0].tolist(), "codes": candidate[1].tolist(), "batch": batch.tolist(),
                      "weights": weights.tolist(), "group_delta": differences.tolist(), "combined": overall})
    if equal:
        hold_batch = train
    else:
        hold_batch = probe if variable else train
    anchor, weights = score(hold_batch, None)
    forwards += 1
    hold_values = np.stack([score(hold_batch, cand)[0] - anchor for cand in hold])
    forwards += len(hold)
    truth = hold_values @ weights
    out = []
    predictions = {}
    for name, (group_fields, grouped) in fields.items():
        separate = np.column_stack([np.asarray([field.predict_delta(base, *cand) for cand in hold]) for field in group_fields])
        combined = separate @ weights if len(group_fields) == 2 else separate[:, 0]
        predictions[name] = combined
        group_prediction = separate if grouped else combined[:, None]
        entry = {"method": name, "state_bytes": sum(f.bytes() for f in group_fields),
                 "group_mae": np.mean(np.abs(group_prediction - hold_values), axis=0).tolist(),
                 **metrics(combined, truth)}
        out.append(entry)
    if equal:
        error = float(np.max(np.abs(predictions["S0"] - predictions["S1-identical"])))
        assert error < 1e-7, error
    else:
        error = None
    return {"equal_weights": equal, "variable_batches": variable, "invariance_error": error,
            "diagnostic_forwards": forwards, "results": out, "observations": saved,
            "held_weights": weights.tolist(), "held_group_deltas": hold_values.tolist(),
            "held_candidates": [[a.tolist(), q.tolist()] for a, q in hold], "axes": axes_full.tolist(),
            "base": base.tolist(), "held_batch": hold_batch.tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--source", choices=["directions", "partial", "groups", "all"], default="all")
    p.add_argument("--output-root", type=Path, default=ROOT / "runs")
    args = p.parse_args()
    config = json.loads((ROOT / "configs/experiments/E516.json").read_text())
    ref = json.loads((ROOT / config["reference"]).read_text())
    learning = json.loads((ROOT / config["learning"]).read_text())
    seeds = args.seeds or ([config["pilot_seed"]] if args.smoke or args.pilot else config["seeds"])
    cases = ["D1", "D3"] if args.smoke else config["datasets"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    scales = legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]), *learning["int4_bounds"]).scales
    data = {}
    for name in cases:
        if name in ("D1", "D2"):
            split = datasets_for(name, learning, ref)
            data[name] = (split["train"], None, split["validation"])
        else:
            split = generate(name, ref["data"], ref["model"]["context"], 51353)
            data[name] = (torch.from_numpy(split["train"][0]), split["train"][1], torch.from_numpy(split["validation"][0]))
    now = datetime.now(timezone.utc)
    out = args.output_root / "E516" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out / "config.json", {"plan": config, "seeds": seeds, "source": args.source,
                                     "reference": ref, "learning": learning, "smoke": args.smoke})
    meta = {"status": "running", "commit": subprocess.check_output(["git", "rev-parse", "HEAD"],cwd=ROOT,text=True).strip(),
            "device": "cpu", "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
            "started_at": now.isoformat()}
    write_json(out / "metadata.json", meta)
    result = {"partial": [], "directions": [], "groups": []}
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            initial = legacy.old.Decoder(**ref["model"])
            for kind, (tokens, tags, validation) in data.items():
                identity = {"seed": seed, "dataset": kind}
                if args.source in ("directions", "all") and kind in ("D1", "D2"):
                    rows = eval_directions(initial, scales, learning, ref, tokens, config, seed, args.smoke, validation)
                    result["directions"].extend(identity | row for row in rows)
                    print(f"Completed directions {kind} {seed}", flush=True)
                if args.source in ("partial", "all") and kind in ("D1", "D2"):
                    _, integer, _ = legacy.build_arm("rbf", initial, scales, {}, learning, ref)
                    row = exact_partial(integer, tokens[:learning["batch_size"]], config, seed, args.smoke)
                    result["partial"].append(identity | row)
                    print(f"Completed partial {kind} {seed}", flush=True)
                if args.source in ("groups", "all"):
                    _, integer, _ = legacy.build_arm("rbf", initial, scales, {}, learning, ref)
                    cases = [(False, False), (True, False), (False, True)]
                    for equal, variable in cases:
                        row = group_panel(integer, tokens, tags, kind, config, learning, seed, args.smoke, equal, variable)
                        result["groups"].append(identity | row)
                    print(f"Completed groups {kind} {seed}", flush=True)
                write_json(out / "summary.json", result)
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
