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
from landscape.search import budgeted_oracle, summarize_episodes
from landscape.surrogate import grid_kernel, predict_grid
from landscape.transitions import transition_episode, transition_masks


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(config, raw, smoke, output):
    with np.load(io.BytesIO(raw)) as archive:
        curves = {key: archive[key].ravel() for key in archive.files if int(key.split("_")[0][1:]) in config["seed_set"]}
    if len(curves) != 32 or any(v.shape != (256,) or not np.isfinite(v).all() for v in curves.values()):
        raise ValueError("Expected 32 finite E202 test curves")
    if smoke:
        curves = dict(list(curves.items())[:2])
        config = config | {"episode_seeds": config["episode_seeds"][:1], "budgets": [8]}
    tasks = list(product(curves, config["episode_seeds"]))
    truth = np.stack([curves[key] for key, _ in tasks])
    optimum = truth.min(axis=1)
    spread = truth.max(axis=1) - optimum
    kernel = grid_kernel((16, 16), config["rbf_length"], 0)
    topology = transition_masks((16, 16))
    cap = max(config["budgets"])
    traces = {"surface_keys": np.array([key for key, _ in tasks]), "seed": np.array([seed for _, seed in tasks])}
    outputs = {}

    def score(observed, values):
        return predict_grid(kernel, observed, values, config["rbf_ridge"])

    for name in config["methods"]:
        mode = "local" if name == "local_metropolis" else name
        temperature = config["temperature_fraction_of_initial_range"] if name == "local_metropolis" else 0.0
        episodes = []
        for key, seed in tasks:
            initial = np.random.default_rng(seed).choice(256, config["initial_count"], replace=False)
            episodes.append(transition_episode(initial, cap, budgeted_oracle(curves[key], cap), score, topology[mode],
                                               np.random.default_rng(seed + 100000), temperature))
        arrays = {key: np.stack([row[key] for row in episodes]) for key in episodes[0]}
        result, best, relative = summarize_episodes(truth, arrays["point"], arrays["loss"], arrays["elapsed"],
                                                    config["budgets"], config["range_fraction_target"])
        for budget, row in result.items():
            state_regret = np.maximum(arrays["state_loss"][:, budget - 1] - optimum, 0)
            state_normalized = np.divide(state_regret, spread, out=np.zeros_like(spread), where=spread > 0)
            row.update(
                state_mean_regret=float(state_regret.mean()),
                state_mean_range_normalized_regret=float(state_normalized.mean()),
                state_exact_minimum_fraction=float(np.mean(state_regret == 0)),
                accepted_per_episode=float(arrays["accepted"][:, :budget].sum(axis=1).mean()),
                uphill_per_episode=float(arrays["uphill"][:, :budget].sum(axis=1).mean()),
                restarts_per_episode=float(arrays["restart"][:, :budget].sum(axis=1).mean()),
            )
        arrays["best_loss"] = best
        arrays["relative_regret"] = relative
        traces.update({f"{name}_{key}": array for key, array in arrays.items()})
        outputs[name] = result
    np.savez_compressed(output / "trajectories.npz", **traces)
    return {
        "evaluation_surfaces": len(curves), "episodes_per_method": len(tasks),
        "lookup_evaluations": len(tasks) * cap * len(config["methods"]),
        "best_by_budget": outputs, "kernel_bytes": kernel.nbytes,
        "topology_bytes_per_method": next(iter(topology.values())).nbytes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfaces", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw_config = (ROOT / "configs/experiments/E303.json").read_bytes()
    own = json.loads(raw_config)
    base_raw = (ROOT / own["base_search"]).read_bytes()
    config = json.loads(base_raw) | own
    raw = args.surfaces.read_bytes()
    if sha(raw) != config["surfaces_sha256"]:
        parser.error("E202 surface archive hash mismatch")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['episode_seeds'][0]}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E303" / run_id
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
