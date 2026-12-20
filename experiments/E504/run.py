import argparse
import json
import platform
import subprocess
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.E503.run import fixed_conditions, rbf_matrix, score
from landscape.panels import sha256, write_json


def fit(kernel, values, observations, ridge, need_loo=False):
    exact = values[observations]
    mean = exact.mean()
    gram = kernel[np.ix_(observations, observations)] + ridge * np.eye(len(observations))
    factor = cho_factor(gram)
    alpha = cho_solve(factor, exact - mean)
    predictions = mean + kernel[:, observations] @ alpha
    loss = None
    if need_loo:
        inverse = cho_solve(factor, np.eye(len(observations)))
        # Recompute the constant mean when removing an observation from the fold.
        correction = cho_solve(factor, np.ones(len(observations)))
        errors = (alpha + correction * ((exact - mean) / (len(observations) - 1))) / inverse.diagonal()
        loss = float(np.mean(errors**2))
    return predictions, loss


def predictions(method, config, kernels, values, observed, budget):
    stage = int(np.searchsorted(config["budgets"], budget, side="left"))
    if method == "mixture":
        keys, weights = config["mix_widths"], np.full(len(config["mix_widths"]), 1 / len(config["mix_widths"]))
    elif method == "adaptive":
        keys = config["mix_widths"]
        errors = np.asarray([fit(kernels[key], values, observed, config["ridge"], need_loo=True)[1] for key in keys])
        scale = max(float(np.median(errors)), 1e-24)
        weights = np.exp(-(errors - errors.min()) / scale)
        weights /= weights.sum()
    else:
        schedule = config["wide_first"]
        width = schedule[stage] if method == "wide_first" else (
            schedule[::-1][stage] if method == "narrow_first" else float(method)
        )
        return fit(kernels[width], values, observed, config["ridge"])[0], {str(width): 1.0}
    kernel = sum(weight * kernels[key] for key, weight in zip(keys, weights, strict=True))
    return fit(kernel, values, observed, config["ridge"])[0], dict(zip(map(str, keys), map(float, weights), strict=True))


def static_comparison(config, name, values, points, kernels, methods, seed):
    order = np.random.default_rng(seed).permutation(len(points))
    test = order[max(config["budgets"]):]
    distances = cdist(points, points)
    out = []
    for budget in config["budgets"]:
        observed = order[:budget]
        nearest = distances[np.ix_(test, observed)].min(axis=1)
        near = nearest <= np.median(nearest)
        for method in methods:
            start = perf_counter()
            pred, weights = predictions(method, config, kernels, values, observed, budget)
            seconds = perf_counter() - start
            estimate = pred.copy()
            estimate[observed] = values[observed]
            errors = np.abs(values[test] - pred[test])
            out.append({"panel": name, "mask_seed": seed, "method": method, "budget": budget, "seconds": seconds,
                        "observed": observed.tolist(), "held_out": test.tolist(), "weights": weights,
                        "near_mae": float(errors[near].mean()), "far_mae": float(errors[~near].mean())
                        if not near.all() else None,
                        "regret": float(values[np.argmin(estimate)] - values.min()), **score(values[test], pred[test])})
    return out


def search_comparison(config, name, values, points, kernels, methods, seed):
    order = np.random.default_rng(seed).permutation(len(points))
    reserved_count = int(np.ceil(config["reserved_fraction"] * len(points)))
    reserved, eligible = order[:reserved_count], order[reserved_count:]
    initial = eligible[:config["search_initial"]].tolist()
    sequential = []
    for method in methods:
        observed = initial.copy()
        seconds = 0.
        while len(observed) <= max(config["budgets"]):
            count = len(observed)
            start = perf_counter()
            pred, weights = predictions(method, config, kernels, values, observed, count)
            seconds += perf_counter() - start
            if count in config["budgets"]:
                sequential.append({"panel": name, "mask_seed": seed, "method": method, "budget": count,
                                   "seconds": seconds, "observed": observed.copy(), "held_out": reserved.tolist(),
                                   "weights": weights, "pool_regret": float(values[observed].min() - values[eligible].min()),
                                   "regret": float(values[observed].min() - values.min()),
                                   **score(values[reserved], pred[reserved])})
            if count == max(config["budgets"]):
                break
            candidates = np.setdiff1d(eligible, observed)
            observed.append(int(candidates[np.argmin(pred[candidates])]))
    return sequential


def calibrated_width(config, conditions):
    results = defaultdict(list)
    methods = list(map(str, config["widths"]))
    for name, values, points in conditions:
        kernels = {width: rbf_matrix(points, width) for width in config["widths"]}
        for row in static_comparison(config, name, values, points, kernels, methods, config["tune_mask_seed"]):
            if row["nrmse"] is not None:
                results[row["method"]].append(row["nrmse"])
    scores = {method: float(np.mean(values)) for method, values in results.items()}
    return min(scores, key=scores.get), scores


def context_comparison(config, path, smoke):
    records = json.loads(path.read_text())
    panels = {}
    for row in records:
        key = row["condition"]
        if key.startswith("s0_"):
            continue
        if "held_out" in row:
            panels[key] = row, []
        else:
            panels[key][1].append(row)
    if smoke:
        panels = dict(list(panels.items())[:1])
    rows = []
    methods = list(map(str, config["widths"])) + ["mixture", "wide_first", "narrow_first", "adaptive"]
    for key, (setup, phases) in panels.items():
        test = [tuple(point) for point in setup["held_out"]]
        observed = {point: loss for phase in phases for point, loss in
                    zip(map(tuple, phase["points"]), phase["losses"], strict=True)}
        if not set(test).isdisjoint(observed):
            raise ValueError("Reserved states appeared in observations")
        points = np.asarray([*observed, *test])
        arcs = np.asarray(setup["codes"])[np.arange(points.shape[1]), points]
        differences = np.abs(arcs[:, None, :] - arcs[None, :, :])
        counts = np.stack([np.count_nonzero(differences == d, axis=2) for d in range(16)])
        kernels = {width: np.einsum("k,kij->ij", np.exp(-np.arange(16)**2 / (2 * width**2)), counts)
                   / points.shape[1] for width in config["widths"]}
        values = np.asarray([*observed.values(), *setup["held_out_losses"]])
        reserved = np.arange(len(observed), len(values))
        indices = {point: i for i, point in enumerate(observed)}
        for stage, budget in enumerate(config["budgets"], 1):
            count = (len(phases) * stage + len(config["budgets"]) - 1)//len(config["budgets"])
            known = list(dict.fromkeys(indices[tuple(point)] for phase in phases[:count] for point in phase["points"]))
            for method in methods:
                start = perf_counter()
                pred, weights = predictions(method, config, kernels, values, known, budget)
                seconds = perf_counter() - start
                held = pred[reserved]
                truth = values[reserved]
                delta = (held[1::2] - held[::2]) - (truth[1::2] - truth[::2])
                rows.append({"panel": key, "stage": stage, "method": method, "seconds": seconds,
                             "dimension": points.shape[1], "observations": len(known), "weights": weights,
                             "delta_mae": float(np.abs(delta).mean()), **score(truth, held)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    for name in ("two-axis", "four-axis", "panel-setup"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--context-observations", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/experiments/E504.json").read_text())
    setup = json.loads(args.panel_setup.read_text())["panels"]
    fit_cases = list(fixed_conditions(args.two_axis, args.four_axis, setup, [0]))
    evaluation = list(fixed_conditions(args.two_axis, args.four_axis, setup, [1, 2]))
    if args.smoke:
        fit_cases = fit_cases[:2]
        evaluation = evaluation[:2]
        config["mask_seeds"] = config["mask_seeds"][:1]
    now = datetime.now(timezone.utc)
    output = args.output_root / "E504" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    meta = {"status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "platform": platform.platform(), "numpy": np.__version__, "device": "cpu",
            "inputs_sha256": {name: sha256(getattr(args, name).read_bytes())
                              for name in ("two_axis", "four_axis", "panel_setup")}}
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        width, tuning = calibrated_width(config, fit_cases)
        static = []
        search = []
        for name, values, points in evaluation:
            kernels = {key: rbf_matrix(points, key) for key in config["widths"]}
            methods = list(map(str, config["widths"])) + ["mixture", "wide_first", "narrow_first", "adaptive"]
            search_methods = list(dict.fromkeys([width, "12.0", "mixture", "wide_first", "narrow_first", "adaptive"]))
            for seed in config["mask_seeds"]:
                static.extend(static_comparison(config, name, values, points, kernels, methods, seed))
                search.extend(search_comparison(config, name, values, points, kernels, search_methods, seed))
        write_json(output / "restoration.json", static)
        write_json(output / "search.json", search)
        context = context_comparison(config, args.context_observations, args.smoke) if args.context_observations else []
        if context:
            write_json(output / "context-width.json", context)
            meta["inputs_sha256"]["context_observations"] = sha256(args.context_observations.read_bytes())
        write_json(output / "summary.json", {"restoration_rows": len(static), "search_rows": len(search),
                                             "context_rows": len(context),
                                             "calibrated_width": width, "tuning_nrmse": tuning,
                                             "elapsed_seconds": perf_counter() - start, "transformer_forwards": 0})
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
