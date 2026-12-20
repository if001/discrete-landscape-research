import argparse
import hashlib
import io
import json
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.search import budgeted_oracle, episode, greedy_policy, summarize_episodes, uniform
from landscape.surrogate import grid_kernel, predict_grid
from landscape.uncertainty import condition_gaussian


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def forecast(kernel, ridge, observed, values):
    mean = predict_grid(kernel, observed, values, ridge)
    _, std = condition_gaussian(kernel, observed, values, ridge)
    floor = max(np.finfo(float).eps * max(abs(values.mean()), 1.0), values.std() * 1e-8)
    return mean, np.maximum(std, floor)


def calibrate(kernel, config, curves):
    factors = {}
    ridge = config["rbf_ridge"]
    for count in config["coverage_prefixes"]:
        scores = []
        for truth, mask_seed in product(curves.values(), config["calibration_seeds"]):
            order = np.random.default_rng(mask_seed).permutation(len(truth))
            observed, held = order[:count], order[count:]
            mean, std = forecast(kernel, ridge, observed, truth[observed])
            scores.extend((np.abs(truth[held] - mean[held]) / std[held]).tolist())
        factors[count] = float(np.quantile(scores, config["coverage"], method="higher"))
    return factors


def make_policy(name, config, kernel, factors):
    ridge = config["rbf_ridge"]
    if name == "uniform":
        return uniform
    if name == "rbf_greedy":
        return greedy_policy(kernel, ridge)
    coordinates = np.indices((16, 16)).reshape(2, -1).T
    coarse = ((coordinates % config["coarse_stride"] == 0) | (coordinates == 15)).all(axis=1)

    def choose(obs, values, unseen, rng):
        if name == "calibrated_lcb":
            mean, std = forecast(kernel, ridge, obs, values)
            count = max(count for count in factors if count <= len(obs))
            score = mean - factors[count] * std
        else:
            score = predict_grid(kernel, obs, values, ridge)
            if name == "near":
                center = coordinates[obs[values.argmin()]]
                inside = np.abs(coordinates[unseen] - center).sum(axis=1) <= config["near_distance"]
                if inside.any():
                    unseen = unseen[inside]
            elif name == "coarse_to_fine" and len(obs) < config["coarse_until"]:
                inside = coarse[unseen]
                if inside.any():
                    unseen = unseen[inside]
        return int(unseen[score[unseen].argmin()])

    return choose


def measure_coverage(kernel, ridge, factors, truth, positions, losses):
    coverage = {}
    for count, factor in factors.items():
        obs = positions[:count]
        held = np.ones(len(truth), dtype=bool)
        held[obs] = False
        mean, std = forecast(kernel, ridge, obs, losses[:count])
        coverage[count] = float(np.mean(np.abs(truth[held] - mean[held]) <= factor * std[held]))
    return coverage


def run(config, raw, smoke, output):
    with np.load(io.BytesIO(raw)) as archive:
        all_curves = {key: archive[key].ravel() for key in archive.files}
    if len(all_curves) != 48 or any(v.shape != (256,) or not np.isfinite(v).all() for v in all_curves.values()):
        raise ValueError("Expected 48 finite E202 surfaces")
    development = {k: v for k, v in all_curves.items() if int(k.split("_")[0][1:]) == config["calibration_id"]}
    curves = {k: v for k, v in all_curves.items() if int(k.split("_")[0][1:]) in config["seed_set"]}
    if not development or not curves or set(development) & set(curves):
        raise ValueError("Expected distinct calibration and evaluation curves")
    if smoke:
        development = dict(list(development.items())[:2])
        curves = dict(list(curves.items())[:2])
        config = config | {"episode_seeds": config["episode_seeds"][:1], "budgets": [8],
                           "coverage_prefixes": [4, 8], "calibration_seeds": config["calibration_seeds"][:2]}
    kernel = grid_kernel((16, 16), config["rbf_length"], 0)
    factors = calibrate(kernel, config, development)
    write(output / "calibration.json", {"curves": list(development), "factors": factors,
                                         "nominal": config["coverage"], "mask_seeds": config["calibration_seeds"]})
    tasks = list(product(curves, config["episode_seeds"]))
    truth = np.stack([curves[key] for key, _ in tasks])
    traces = {"surface_keys": np.array([key for key, _ in tasks]), "seed": np.array([seed for _, seed in tasks])}
    results, relative_by_method, coverage = {}, {}, {}
    cap = max(config["budgets"])
    for name in config["methods"]:
        policy = make_policy(name, config, kernel, factors)
        episodes = []
        for key, seed in tasks:
            initial = np.random.default_rng(seed).choice(256, config["initial_count"], replace=False)
            episodes.append(episode(256, initial, cap, budgeted_oracle(curves[key], cap), policy,
                                    np.random.default_rng(seed + 100000)))
        positions, losses, times = map(np.stack, zip(*episodes, strict=True))
        stats, best, relative = summarize_episodes(truth, positions, losses, times, config["budgets"],
                                                   config["range_fraction_target"])
        results[name] = stats
        relative_by_method[name] = relative
        if name in ("uniform", "calibrated_lcb"):
            measured = [
                measure_coverage(kernel, config["rbf_ridge"], factors, grid, points, vals)
                for grid, points, vals in zip(truth, positions, losses, strict=True)
            ]
            coverage[name] = {k: float(np.mean([m[k] for m in measured])) for k in factors}
        for label, array in (("point", positions), ("loss", losses), ("elapsed", times),
                             ("best_loss", best), ("relative_regret", relative)):
            traces[f"{name}_{label}"] = array
    np.savez_compressed(output / "trajectories.npz", **traces)
    primary = config["primary_budget"]
    greedy = relative_by_method["rbf_greedy"][:, primary - 1]
    pairs = {}
    for name in config["methods"]:
        if name == "rbf_greedy":
            continue
        other = relative_by_method[name][:, primary - 1]
        pairs[name] = {"greedy_better": int(np.sum(greedy < other)), "same": int(np.sum(greedy == other)),
                       "alternative_better": int(np.sum(greedy > other))}
    return {
        "evaluation_surfaces": len(curves), "calibration_surfaces": len(development),
        "episodes_per_method": len(tasks), "lookup_evaluations": cap * len(tasks) * len(config["methods"]),
        "best_by_budget": results, "paired_primary": pairs, "coverage": coverage, "kernel_bytes": kernel.nbytes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfaces", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw_config = (ROOT / "configs/experiments/E302.json").read_bytes()
    own = json.loads(raw_config)
    base_raw = (ROOT / own["base_search"]).read_bytes()
    config = json.loads(base_raw) | own
    raw = args.surfaces.read_bytes()
    if sha(raw) != config["surfaces_sha256"]:
        parser.error("E202 surface archive hash mismatch")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['episode_seeds'][0]}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E302" / run_id
    output.mkdir(parents=True)
    meta = {"run_id": run_id, "status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": sha(raw_config), "base_config_sha256": sha(base_raw), "surfaces_sha256": sha(raw),
            "source_run": config["source_run"], "device": "cpu", "python": platform.python_version(),
            "numpy": np.__version__, "platform": platform.platform()}
    write(output / "metadata.json", meta)
    start = perf_counter()
    try:
        summary = run(config, raw, args.smoke, output)
        write(output / "summary.json", {**summary, "elapsed_seconds": perf_counter() - start,
                                       "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        meta["ended_at"] = datetime.now(timezone.utc).isoformat()
        write(output / "metadata.json", meta)
    print(output.resolve())


if __name__ == "__main__":
    main()
