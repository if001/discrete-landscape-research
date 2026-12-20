import argparse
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
from landscape.panels import ReferencePanels, nested_grid, sha256, three_codes, write_json
from landscape.search import budgeted_oracle, coordinate_policy, episode, greedy_policy, neighbors_table, summarize_episodes, uniform


def evaluate_surfaces(reference, config, output):
    truth = {}
    panels = {}
    hashes = {}
    for seed in config["seeds"]:
        hashes[seed] = reference.load(seed, config["step"])
        for group, raw_axes in config["groups"].items():
            axes = [(name, tuple(index)) for name, index in raw_axes]
            anchors = reference.anchor(axes)
            states = [three_codes(anchor, config["codes"]) for anchor in anchors]
            shape = tuple(map(len, states))
            for dataset in config["datasets"]:
                key = f"s{seed}_{group}_{dataset}"
                grid = np.array([reference.loss(dataset, axes, codes) for codes in product(*states)]).reshape(shape)
                if not np.isfinite(grid).all():
                    raise RuntimeError(f"Non-finite surface: {key}")
                truth[key] = grid
                panels[key] = {"seed": seed, "group": group, "dataset": dataset,
                               "axes": axes, "anchors": anchors, "states": states}
        reference.assert_restored()
    np.savez_compressed(output / "surfaces.npz", **truth)
    write_json(output / "panel-setup.json", {"panels": panels, "checkpoints": hashes,
                                            "observation_indices": reference.indices.tolist(),
                                            "grid_forward_calls": reference.forward_calls, "grid_tokens": reference.tokens})
    return truth, panels


def sliced_search(config, truth, panels, dimension):
    shape = (3,) * dimension
    size = 3**dimension
    neighbor = neighbors_table(shape)
    tasks = list(product(truth, config["episode_seeds"]))
    budgets = [k for k in config["budgets"] if k <= size]
    cap = max(budgets)
    sliced = {key: nested_grid(grid, panels[key]["states"], panels[key]["anchors"], dimension).ravel()
              for key, grid in truth.items()}
    # Compare length scales in INT4 code units, including a displaced anchor.
    kernels = {}
    for key, panel in panels.items():
        states = tuple(tuple(axis) for axis in panel["states"][:dimension])
        if states not in kernels:
            points = np.array(list(product(*states)), dtype=float)
            distance = np.sum((points[:, None] - points[None, :]) ** 2, axis=2)
            kernels[states] = np.exp(-distance / (2 * config["rbf_length_codes"]**2))
    dense = np.stack([sliced[key] for key, _ in tasks])
    traces = {"surface_keys": np.array([key for key, _ in tasks]), "episode_seed": np.array([seed for _, seed in tasks])}
    summary = {}
    for method in ("uniform", "coordinate", "rbf"):
        results = []
        for key, seed in tasks:
            initial = np.random.default_rng(seed).choice(size, config["initial_count"], replace=False)
            states = tuple(tuple(axis) for axis in panels[key]["states"][:dimension])
            if method == "rbf":
                policy = greedy_policy(kernels[states], config["rbf_ridge"])
            elif method == "coordinate":
                policy = coordinate_policy(neighbor)
            else:
                policy = uniform
            results.append(episode(size, initial, cap, budgeted_oracle(sliced[key], cap), policy,
                                   np.random.default_rng(seed + 100000)))
        points, losses, times = map(np.stack, zip(*results, strict=True))
        scores, best, relative = summarize_episodes(dense, points, losses, times, budgets,
                                                    config["range_fraction_target"])
        summary[method] = scores
        for name, array in (("point", points), ("loss", losses), ("time", times),
                            ("best", best), ("relative", relative)):
            traces[f"{method}_{name}"] = array
    return summary, traces, {"cells": size, "budgets": budgets, "curves": len(sliced),
                             "episodes_per_method": len(tasks), "lookups": len(tasks) * cap * 3,
                             "bytes_per_kernel": size * size * 8,
                             "kernel_cache_bytes": sum(x.nbytes for x in kernels.values())}


def verify(reference, config, panels, runs):
    queries = {}
    for dimension, traces, setup in runs:
        for method in ("uniform", "coordinate", "rbf"):
            for row, key in enumerate(traces["surface_keys"]):
                panel = panels[str(key)]
                for budget in setup["budgets"]:
                    pick = int(traces[f"{method}_loss"][row, :budget].argmin())
                    point = traces[f"{method}_point"][row, pick]
                    codes = tuple(panel["states"][i][index] for i, index in enumerate(
                        np.unravel_index(point, (3,) * dimension)
                    )) + tuple(panel["anchors"][dimension:])
                    expected = float(traces[f"{method}_loss"][row, pick])
                    query = (str(key), codes)
                    if query in queries and queries[query] != expected:
                        raise RuntimeError("Nested evaluation is inconsistent")
                    queries[query] = expected
    before_calls, before_tokens = reference.forward_calls, reference.tokens
    current = None
    records = []
    for (key, codes), expected in sorted(queries.items()):
        panel = panels[key]
        if panel["seed"] != current:
            reference.load(panel["seed"], config["step"])
            current = panel["seed"]
        actual = reference.loss(panel["dataset"], panel["axes"], codes)
        if abs(actual - expected) > config["live_atol"]:
            raise RuntimeError(f"Forward verification differs for {key} {codes}")
        records.append({"panel": key, "codes": codes, "lookup_loss": expected, "forward_loss": actual})
    reference.assert_restored()
    return {"cases": len(records), "forward_calls": reference.forward_calls - before_calls,
            "tokens": reference.tokens - before_tokens,
            "maximum_absolute_difference": max(abs(row["lookup_loss"] - row["forward_loss"]) for row in records),
            "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-archive", type=Path, required=True)
    parser.add_argument("--seed0-checkpoints", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw = (ROOT / "configs/experiments/E401.json").read_bytes()
    config = json.loads(raw)
    if args.smoke:
        config.update(seeds=[1], groups={"qk_l0": config["groups"]["qk_l0"]}, datasets=["d1"],
                      episode_seeds=config["episode_seeds"][:1], budgets=[6], axes=[2, 4])
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['episode_seeds'][0]}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E401" / run_id
    output.mkdir(parents=True)
    meta = {"run_id": run_id, "status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": sha256(raw), "checkpoint_archive_sha256": config["checkpoint_archive_sha256"],
            "device": "cpu", "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        reference = ReferencePanels(ROOT, config, args.checkpoint_archive, args.seed0_checkpoints)
        truth, panels = evaluate_surfaces(reference, config, output)
        results = {}
        runs = []
        for dimension in config["axes"]:
            study, traces, setup = sliced_search(config, truth, panels, dimension)
            np.savez_compressed(output / f"search-{dimension}d.npz", **traces)
            results[dimension] = {"setup": setup, "methods": study}
            runs.append((dimension, traces, setup))
        verified = verify(reference, config, panels, runs)
        write_json(output / "live-verification.json", verified)
        write_json(output / "summary.json", {
            "dimensions": results, "verified": {k: v for k, v in verified.items() if k != "records"},
            "elapsed_seconds": perf_counter() - start, "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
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
