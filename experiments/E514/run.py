"""Compare coupled fields on artificial and fixed Transformer loss observations."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from landscape.joint_surface import JointSurface, Observation, directions


def write_json(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")


def difference(base, point, delta=0.):
    axes = np.flatnonzero(base != point)
    return Observation(base, axes, point[axes], float(delta))


def metrics(predicted, truth):
    errors = predicted - truth
    std = float(np.std(truth))
    meaningful = np.abs(truth) > 1e-8
    p_rank = ranks(predicted)
    t_rank = ranks(truth)
    centered_p, centered_t = p_rank - p_rank.mean(), t_rank - t_rank.mean()
    denom = np.linalg.norm(centered_p) * np.linalg.norm(centered_t)
    rmse = float(np.sqrt(np.mean(errors**2)))
    return {"mae": float(np.mean(np.abs(errors))), "rmse": rmse,
            "nrmse": rmse / std if std > 1e-12 else None,
            "spearman": float(centered_p @ centered_t / denom) if denom else None,
            "sign_accuracy": float(np.mean(np.sign(predicted[meaningful]) == np.sign(truth[meaningful]))) if meaningful.any() else None,
            "best_regret": float(truth[np.argmin(predicted)] - truth.min())}


def ranks(values):
    order = np.argsort(values, kind="stable")
    _, inverse, count = np.unique(values[order], return_inverse=True, return_counts=True)
    ordered_ranks = np.cumsum(count) - (count + 1) / 2
    result = np.empty(len(values), float)
    result[order] = ordered_ranks[inverse]
    return result


def field(method, dim, plan, rng, width, *, oracle=None, blocks=None):
    cap = plan["state_budgets"]["all" if dim > 256 else "partial"]
    kwargs = {"max_bytes": cap}
    if method == "linear":
        kwargs["additive"] = "linear"
    elif method == "pair":
        max_pairs = max(0, (cap - JointSurface(dim).bytes()) // (16 * 16 * 4 + 8))
        kwargs["pairs"] = [(i, i + 1) for i in range(0, dim - 1, 2)][:max_pairs]
    elif method.startswith("joint"):
        kwargs["joint_width"] = width
        if method == "joint-only":
            kwargs["additive"] = "none"
    elif method == "oracle":
        kwargs["projection"] = oracle
    elif method.startswith("mode"):
        rank = int(method.removeprefix("mode").removeprefix("-rbf").removeprefix("-block"))
        kwargs["projection"] = directions(dim, rank, rng, blocks if "block" in method else None)
        if "rbf" in method:
            kwargs["projection_width"] = .5
        if dim > 256 and rank > 8:
            kwargs["max_bytes"] = None
    return JointSurface(dim, **kwargs)


def artificial_energy(points, optimum, latent, regime):
    coupling = {"additive": 0., "weak": .35, "strong": 2., "nonlinear": 2.}[regime]
    relative = (points.astype(np.float64) - optimum) / 7.5
    projected = relative @ latent
    interaction = projected**2
    if regime == "nonlinear":
        interaction += .7 * (1 - np.cos(3 * projected))
    return np.mean(relative**2, axis=1) + coupling * np.mean(interaction, axis=1)


def synthetic_panel(dim, rng, held_count, max_observations, regime, upper=False):
    choices = np.arange(16, dtype=np.int8) if dim not in (4, 6) else np.array([2, 8, 13], np.int8)
    grid = None
    if dim <= 6:
        grid = np.asarray(list(itertools.product(choices, repeat=dim)), dtype=np.int8)
    optimum = rng.choice(choices, dim)
    latent = directions(dim, min(dim, 4), rng)

    def energy(points):
        return artificial_energy(points, optimum, latent, regime)

    anchor = rng.choice(choices, dim)
    quartet_count = min(16, max(1, held_count // 4))
    if grid is not None:
        held_count = min(held_count, max(8, len(grid) - max_observations - 5))
        quartet_count = min(quartet_count, max(1, (len(grid) - 1 - max_observations - held_count) // 4))
    quartets = []
    reserved = {anchor.tobytes()}
    for _ in range(quartet_count):
        for attempt in range(100):
            center = rng.choice(choices, dim)
            axes = rng.choice(dim, 2, replace=False)
            alternatives = [rng.choice(choices[choices != center[axis]]) for axis in axes]
            first, second = center.copy(), center.copy()
            first[axes[0]], second[axes[1]] = alternatives
            both = first.copy()
            both[axes[1]] = alternatives[1]
            points = np.stack((center, first, second, both))
            keys = {point.tobytes() for point in points}
            if reserved.isdisjoint(keys):
                reserved.update(keys)
                quartets.append(points)
                break
    if grid is not None:
        ordered = grid[rng.permutation(len(grid))]
        available = np.array([row for row in ordered if row.tobytes() not in reserved])
        train_count = min(max_observations, len(available) - held_count)
        seen, held = available[:train_count], available[train_count:]
        if upper:
            seen, held = np.concatenate((seen, held[held_count:])), held[:held_count]
    else:
        rows = []
        while len(rows) < max_observations + held_count:
            point = rng.choice(choices, dim)
            key = point.tobytes()
            if key not in reserved:
                reserved.add(key)
                rows.append(point)
        seen, held = np.stack(rows[:max_observations]), np.stack(rows[max_observations:])
    pair_points = np.stack(quartets)
    baseline = energy(anchor[None, :])[0]
    labels = energy(pair_points.reshape(-1, dim)).reshape(-1, 4)
    return anchor, seen, energy(seen) - baseline, held, energy(held) - baseline, pair_points, labels, latent


def predictions(surface, base, points):
    records = [difference(base, point) for point in points]
    return np.asarray([surface.predict_delta(row.base, row.axes, row.codes) for row in records])


def score_panel(surface, base, held, held_delta, quartets, quartet_labels, groups):
    predicted = predictions(surface, base, held)
    interactions = []
    new_base_prediction = []
    for origin, left, right, both in quartets:
        pred = predictions(surface, origin, [left, right, both])
        interactions.append(pred[2] - pred[0] - pred[1])
        new_base_prediction.extend(pred)
    new_base_actual = (quartet_labels[:, 1:] - quartet_labels[:, :1]).reshape(-1)
    actual = quartet_labels[:, 3] - quartet_labels[:, 1] - quartet_labels[:, 2] + quartet_labels[:, 0]
    result = {**metrics(predicted, held_delta), "interaction_mae": float(np.mean(np.abs(interactions - actual))),
              "new_base_mae": float(np.mean(np.abs(np.asarray(new_base_prediction) - new_base_actual)))}
    if groups is not None:
        result["group_scores"] = {str(group): metrics(predicted[groups == group], held_delta[groups == group])
                                  for group in np.unique(groups)}
    return result


def evaluate(plan, panel, summary, identity, methods, budgets, projection_seed, blocks=None, groups=None):
    base, seen, labels, held, held_delta, quartets, quartet_labels, oracle = panel
    dim = len(base)
    # Width uses only disclosed observation coordinates. Reuse one width for all methods.
    width = max(float(np.median(np.linalg.norm(seen[:min(8, len(seen))].astype(float) - base, axis=1)) / 7.5), .1)
    budgets = sorted(set(budget for budget in budgets if budget <= len(seen)))
    if not budgets:
        raise ValueError("No observation budget fits the panel")
    for method in methods:
        model = field(method, dim, plan, np.random.default_rng(projection_seed), width, oracle=oracle, blocks=blocks)
        start = perf_counter()
        update_time = 0.
        for i, (point, measured) in enumerate(zip(seen[:max(budgets)], labels[:max(budgets)], strict=True), 1):
            t = perf_counter()
            model.update(difference(base, point, measured))
            update_time += perf_counter() - t
            if i in budgets:
                t = perf_counter()
                scores = score_panel(model, base, held, held_delta, quartets, quartet_labels, groups)
                summary.append({**identity, "method": method, "observations": i, "width": width,
                                "state_bytes": model.bytes(), "centers": len(model.centers),
                                "held_out": len(held), "interaction_checks": len(quartets),
                                "budget_matched": dim <= 256 or method not in ("mode32", "mode64"),
                                "update_seconds": update_time, "evaluation_seconds": perf_counter() - t,
                                "elapsed_seconds": perf_counter() - start, **scores})


def run_synthetic(args, plan, out, summary):
    upper = args.source == "synthetic-upper"
    dimensions = [2, 16] if args.smoke else plan["synthetic_dimensions"]
    if upper:
        dimensions = [dim for dim in dimensions if dim <= 6]
    budgets = [8] if args.smoke else plan["budgets"]
    regimes = ["additive", "strong"] if args.smoke else ["additive", "weak", "strong", "nonlinear"]
    methods = ["rbf", "pair", "joint", "mode8", "oracle"] if args.smoke else plan["methods"] + ["oracle"]
    if upper:
        methods = ["rbf", "pair", "joint", "mode8", "oracle"]
    panels = out / "panels"
    panels.mkdir()
    for seed, dim, regime in itertools.product(args.seeds, dimensions, regimes):
        count = 8 if args.smoke else 64 if dim <= 6 else max(budgets)
        panel = synthetic_panel(dim, np.random.default_rng([seed, dim, regimes.index(regime)]),
                                16 if args.smoke else plan["held_out_points"], count, regime, upper=upper)
        base, seen, observed, held, expected, quartets, values, latent = panel
        np.savez_compressed(panels / f"s{seed}-d{dim}-{regime}.npz", base=base, seen=seen, observed_delta=observed,
                            held=held, held_delta=expected, quartets=quartets, quartet_nll=values,
                            oracle_directions=latent)
        evaluate(plan, panel, summary, {"seed": seed, "dimension": dim, "regime": regime, "source": args.source},
                 methods, [len(seen)] if upper else budgets, seed + 1001)
        write_json(out / "summary.json", summary)
        print(f"Completed synthetic {seed} {dim} {regime}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--source", choices=["synthetic", "synthetic-upper", "contexts", "live", "interactions"], default="synthetic")
    parser.add_argument("--datasets", choices=["D1", "D2"], nargs="+", default=["D1", "D2"])
    parser.add_argument("--stages", choices=[0, 512, 2048], type=int, nargs="+", default=[0, 512, 2048])
    parser.add_argument("--dimensions", choices=[4, 8, 16, 64, 256, 69632], type=int, nargs="+")
    parser.add_argument("--context-archive", type=Path)
    parser.add_argument("--checkpoint-archive", type=Path)
    parser.add_argument("--interaction-archive", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.source == "contexts" and not args.context_archive:
        parser.error("--source contexts requires --context-archive")
    if args.source == "live" and not (args.pilot or args.smoke or args.checkpoint_archive):
        parser.error("--source live requires --checkpoint-archive for confirmation")
    if args.source == "interactions" and not (args.checkpoint_archive and args.interaction_archive):
        parser.error("--source interactions requires checkpoint and interaction archives")
    plan = json.loads((ROOT / "configs/experiments/E514.json").read_text())
    args.seeds = args.seeds or ([plan["pilot_seed"]] if args.smoke or args.pilot else plan["seeds"])
    now = datetime.now(timezone.utc)
    out = args.output_root / "E514" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out / "config.json", {"plan": plan, "arguments": vars(args) | {
        key: str(value) for key, value in vars(args).items() if isinstance(value, Path)}})
    meta = {"status": "running", "started_at": now.isoformat(), "device": args.device, "numpy": np.__version__,
            "platform": platform.platform(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    write_json(out / "metadata.json", meta)
    summary = []
    try:
        if args.source.startswith("synthetic"):
            run_synthetic(args, plan, out, summary)
        else:
            from experiments.E514.live import run_live

            run_live(args, plan, out, summary)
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
