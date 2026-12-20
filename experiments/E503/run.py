import argparse
import itertools
import json
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.panels import ReferencePanels, sha256, three_codes, write_json
from landscape.persistent_surface import RidgeStatistics, SequentialKernel, code_features


def rbf_matrix(points, width):
    squared = cdist(points, points, metric="sqeuclidean")
    return np.exp(-squared / (2 * width**2))


def score(truth, prediction):
    rmse = float(np.sqrt(np.mean((truth - prediction)**2)))
    scale = float(truth.std())
    count = max(1, int(np.ceil(len(truth) * 0.1)))
    ranked = np.argsort(prediction, kind="stable")[:count]
    threshold = np.partition(truth, count - 1)[count - 1]
    low = truth <= threshold
    ranks = np.stack((rankdata(truth), rankdata(prediction)))
    rho = float(np.corrcoef(ranks)[0, 1]) if all(ranks.std(axis=1) > 0) else None
    return {"rmse": rmse, "nrmse": rmse / scale if scale > 0 else None,
            "mae": float(np.mean(np.abs(truth - prediction))), "spearman": rho,
            "low_loss_recall": float(np.count_nonzero(low[ranked]) / np.count_nonzero(low))}


def fixed_conditions(two_axis, four_axis, panel_setup, seeds):
    with np.load(two_axis, allow_pickle=False) as bank:
        for key in bank.files:
            if int(key.split("_")[0][1:]) in seeds:
                yield f"E202/{key}", bank[key].ravel(), np.array(list(itertools.product(range(-8, 8), repeat=2)))
    with np.load(four_axis, allow_pickle=False) as bank:
        for key in bank.files:
            panel = panel_setup[key]
            if panel["seed"] in seeds:
                yield f"E401/{key}", bank[key].ravel(), np.array(list(itertools.product(*panel["states"])))


def fixed_experiment(config, conditions, output):
    results = []
    for name, values, points in conditions:
        kernel = rbf_matrix(points, config["kernel_width"])
        for seed in config["fixed_mask_seeds"]:
            order = np.random.default_rng(seed).permutation(len(values))
            size = config["fixed_observations_per_round"]
            seen = []
            test = order[size * config["fixed_rounds"]:]
            model = SequentialKernel(kernel, config["kernel_ridge"])
            for phase in range(config["fixed_rounds"]):
                current = order[phase * size:(phase + 1) * size]
                seen.extend(current)
                start = perf_counter()
                for i in current:
                    model.add(i, values[i])
                update_time = perf_counter() - start
                test_pred = model.predict(test)
                before = model.predict(np.arange(len(values)))
                model.add(current[0], values[current[0]])
                np.testing.assert_array_equal(model.predict(np.arange(len(values))), before)
                base = {}
                for method, observations in (("latest", current), ("batch", seen)):
                    start = perf_counter()
                    known = np.asarray(observations)
                    sample = values[known]
                    mean = sample.mean()
                    fit = np.linalg.solve(kernel[np.ix_(known, known)] + config["kernel_ridge"] * np.eye(len(sample)),
                                          sample - mean)
                    elapsed = perf_counter() - start
                    base[method] = (mean + kernel[:, known] @ fit, elapsed, len(known)**2*8 + 16*len(known))
                np.testing.assert_allclose(base["batch"][0][test], test_pred, atol=1e-10, rtol=1e-10)
                base["sequential"] = (before, update_time, model.state_bytes)
                for method, (prediction, seconds, bytes_used) in base.items():
                    estimate = prediction.copy()
                    estimate[seen] = values[seen]
                    chosen = int(np.argmin(estimate))
                    results.append({"surface": name, "mask_seed": seed, "round": phase + 1, "method": method,
                                    "observed": list(map(int, current)), "test": test.tolist(),
                                    "regret": float(values[chosen] - values.min()),
                                    "past_mae": float(np.mean(np.abs(prediction[seen] - values[seen]))),
                                    "fit_seconds": seconds, "estimated_fit_state_bytes": bytes_used,
                                    **score(values[test], prediction[test])})
    write_json(output / "fixed.json", results)
    return results


def context_axes(reference, axes, dimension, seed):
    rng = np.random.default_rng(seed)
    extras = []
    names = {name for name, _ in axes}
    for name in sorted(names):
        tensor = reference.discrete.codes[name]
        for flat in rng.choice(tensor.numel(), dimension, replace=False):
            coord = tuple(map(int, np.unravel_index(flat, tuple(tensor.shape))))
            if (name, coord) not in axes:
                extras.append((name, coord))
    if dimension == len(axes):
        return axes
    picks = rng.choice(len(extras), dimension - len(axes), replace=False)
    return axes + [extras[index] for index in picks]


def design(dimension, rounds, test_groups, seed):
    rng = np.random.default_rng(seed)
    groups = []
    held_out = set()
    for _ in range(test_groups):
        while True:
            anchor = tuple(map(int, rng.integers(0, 3, dimension)))
            axis = int(rng.integers(dimension))
            other = list(anchor)
            other[axis] = (other[axis] + 1) % 3
            pair = (anchor, tuple(other))
            if (0,) * dimension not in pair and held_out.isdisjoint(pair):
                break
        held_out.update(pair)
        groups.append(pair)
    training = []
    for index in range(rounds):
        anchor = rng.integers(0, 3, dimension)
        # Cycle through pairs so every axis can contribute observations.
        axis0 = 2*index % dimension
        axis1 = (axis0 + 1 + (2*index)//dimension) % dimension
        axes = (axis0, axis1) if axis0 != axis1 else (axis0, (axis0 + 1) % dimension)
        candidates = []
        for codes in itertools.product(range(3), repeat=2):
            point = anchor.copy()
            point[list(axes)] = codes
            key = tuple(map(int, point))
            if key not in held_out:
                candidates.append(key)
        if not candidates:
            continue
        training.append((axes, tuple(candidates)))
    return groups, training


def ordered_codes(reference, axes, bounds):
    anchor = reference.anchor(axes)
    return [(code, *[value for value in three_codes(code, bounds) if value != code]) for code in anchor]


def context_experiment(config, source, grid, panels, output, groups):
    rows = []
    records = []
    snapshots = {}
    for seed in config["seeds"]:
        source.load(seed, source.config["step"])
        for group, axes_group in groups.items():
            starting_axes = [(name, tuple(index)) for name, index in axes_group]
            for dimension in config["context_dimensions"]:
                axes = context_axes(source, starting_axes, dimension, config["context_seed"])
                codes = ordered_codes(source, axes, source.config["codes"])
                design_seed = config["context_seed"] + dimension
                rounds = max(config["context_rounds"], dimension // 2)
                held_out, rounds_ = design(dimension, rounds, config["context_test_groups"], design_seed)
                held_out = [point for pair in held_out for point in pair]
                pairs = [(axis, axis + 1) for axis in range(0, dimension, 2)]
                for dataset in source.config["datasets"]:
                    label = f"s{seed}_{group}_{dataset}"
                    key = f"{label}_{dimension}"
                    test_calls = train_calls = 0
                    training = {}
                    reserve = {}

                    def observe(points, cache):
                        values = []
                        for position in points:
                            if position not in cache:
                                move = tuple(codes[i][slot] for i, slot in enumerate(position))
                                if dimension == 4:
                                    panel = panels[label]
                                    index = tuple(axis.index(code) for axis, code in zip(panel["states"], move,
                                                                                        strict=True))
                                    cache[position] = float(grid[label][index])
                                else:
                                    cache[position] = source.loss(dataset, axes, move)
                            values.append(cache[position])
                        return np.asarray(values)

                    origin = (0,) * dimension
                    if origin in held_out:
                        raise ValueError("Reserved states cannot include the shared loss offset")
                    offset = observe([origin], training)[0]
                    before = source.forward_calls
                    test_y = observe(held_out, reserve)
                    test_calls += source.forward_calls - before
                    fitters = {
                        "additive": (RidgeStatistics(1 + 2 * dimension, config["context_ridge"]), ()),
                        "pairs": (RidgeStatistics(1 + 2 * dimension + 4 * len(pairs), config["context_ridge"]), pairs),
                    }
                    records.append({"condition": key, "axes": axes, "codes": codes, "pairs": pairs,
                                    "held_out": held_out, "held_out_losses": test_y.tolist(), "origin_loss": offset})

                    def features(points, pair_terms=(), active=None):
                        states = np.asarray(points)
                        if active is not None:
                            states = states[:, active]
                        return np.column_stack((np.ones(len(states)), code_features(states, pair_terms)))

                    for phase, (active, candidates) in enumerate(rounds_, 1):
                        if not set(candidates).isdisjoint(reserve):
                            raise RuntimeError("Held-out state cannot enter training")
                        unseen = [point for point in candidates if point not in training]
                        before = source.forward_calls
                        y = observe(candidates, training)
                        train_calls += source.forward_calls - before
                        fresh = np.asarray([training[point] for point in unseen]) - offset
                        local_x = features(candidates, active=list(active))
                        local = RidgeStatistics(local_x.shape[1], config["context_ridge"])
                        models = {"latest": (local, local_x, y - offset, features(held_out, active=list(active)))}
                        for method, (fit, pair_terms) in fitters.items():
                            # An empty round can revisit states without introducing a new observation.
                            x = features(unseen, pair_terms) if unseen else np.empty((0, len(fit.target)))
                            models[method] = fit, x, fresh, features(held_out, pair_terms)
                        for method, (fit, x, targets, held_x) in models.items():
                            start = perf_counter()
                            fit.add(x, targets)
                            coeff = fit.coefficients()
                            seconds = perf_counter() - start
                            prediction = offset + held_x @ coeff
                            differences = prediction[1::2] - prediction[::2]
                            truth_differences = test_y[1::2] - test_y[::2]
                            rows.append({"condition": key, "dimension": dimension, "round": phase, "method": method,
                                         "observed": len(training), "new": len(unseen), "fit_seconds": seconds,
                                         "fit_state_bytes": fit.state_bytes, "train_forward_calls": train_calls,
                                         "reserved_forward_calls": test_calls,
                                         "delta_mae": float(np.mean(np.abs(truth_differences - differences))),
                                         "delta_sign_accuracy": float(np.mean(np.sign(differences) ==
                                                                             np.sign(truth_differences))),
                                         "pool_regret": float(test_y[np.argmin(prediction)] - test_y.min()),
                                         **score(test_y, prediction)})
                            if phase == len(rounds_):
                                prefix = f"{key}_{method}"
                                snapshots[prefix + "_gram"] = fit.gram
                                snapshots[prefix + "_target"] = fit.target
                                snapshots[prefix + "_held_features"] = held_x
                                snapshots[prefix + "_prediction"] = prediction
                        records.append({"condition": key, "round": phase, "active": list(active),
                                        "points": candidates, "losses": y.tolist()})
        source.assert_restored()
    write_json(output / "context.json", rows)
    write_json(output / "context-observations.json", records)
    snapshot = output / "context-sufficient-statistics.npz"
    np.savez_compressed(snapshot, **snapshots)
    with np.load(snapshot, allow_pickle=False) as saved:
        for row in records:
            if "origin_loss" not in row:
                continue
            for method in ("latest", "additive", "pairs"):
                prefix = f"{row['condition']}_{method}"
                gram = saved[prefix + "_gram"]
                target = saved[prefix + "_target"]
                held = saved[prefix + "_held_features"]
                prediction = row["origin_loss"] + held @ np.linalg.solve(gram, target)
                np.testing.assert_allclose(prediction, saved[prefix + "_prediction"], atol=1e-10, rtol=1e-10)
    return rows


def main():
    parser = argparse.ArgumentParser()
    for name in ("two-axis", "four-axis", "panel-setup", "checkpoint-archive", "seed0-checkpoints"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/experiments/E503.json").read_text())
    ref_cfg = json.loads((ROOT / config["e401_config"]).read_text())
    groups = {key: ref_cfg["groups"][key] for key in ("qk_l0", "ffn_l0")}
    if args.smoke:
        config.update(seeds=[1], fixed_mask_seeds=[50301], context_dimensions=[4, 8],
                      context_rounds=4, context_test_groups=4)
        groups.pop("ffn_l0")
        ref_cfg.update(datasets=["d1"])
    now = datetime.now(timezone.utc)
    output = args.output_root / "E503" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True)
    write_json(output / "config.json", {"experiment": config, "reference": ref_cfg, "context_groups": groups})
    inputs = {name: getattr(args, name) for name in ("two_axis", "four_axis", "panel_setup", "checkpoint_archive")}
    meta = {
        "status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "platform": platform.platform(), "numpy": np.__version__, "device": "cpu",
        "inputs": {name: {"file": path.name, "sha256": sha256(path.read_bytes())} for name, path in inputs.items()},
    }
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        setup = json.loads(args.panel_setup.read_text())["panels"]
        conditions = fixed_conditions(args.two_axis, args.four_axis, setup, config["seeds"])
        fixed = fixed_experiment(config, conditions, output)
        print("Fixed-grid comparison complete", flush=True)
        ref = ReferencePanels(ROOT, ref_cfg, args.checkpoint_archive, args.seed0_checkpoints)
        with np.load(args.four_axis, allow_pickle=False) as grid:
            context = context_experiment(config, ref, grid, setup, output, groups)
        write_json(output / "summary.json", {"fixed_rows": len(fixed), "context_rows": len(context),
                                             "elapsed_seconds": perf_counter() - start,
                                             "transformer_forwards": ref.forward_calls, "evaluated_tokens": ref.tokens})
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        meta["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "metadata.json", meta)
    print(output.resolve())


if __name__ == "__main__":
    main()
