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
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.search import budgeted_oracle, coordinate_policy, episode, greedy_policy, neighbors_table, summarize_episodes, uniform
from landscape.surrogate import grid_kernel


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def benchmark(config, raw, smoke, output):
    with np.load(io.BytesIO(raw)) as archive:
        curves = {key: archive[key].ravel() for key in archive.files if int(key.split("_")[0][1:]) in config["seed_set"]}
    if len(curves) != 32 or any(v.shape != (256,) or not np.isfinite(v).all() for v in curves.values()):
        raise ValueError("Expected 32 finite held-out E202 surfaces")
    if smoke:
        curves = dict(list(curves.items())[:2])
        config = config | {"episode_seeds": config["episode_seeds"][:1], "budgets": [8], "primary_budget": 8}
    ids = list(curves)
    seeds = config["episode_seeds"]
    tasks = [(key, seed) for key in ids for seed in seeds]
    shape = (16, 16)
    size = 256
    cap = max(config["budgets"])
    kernel = grid_kernel(shape, config["rbf_length"], 0)
    neighbors = neighbors_table(shape)
    methods = {"uniform": lambda: uniform, "coordinate": lambda: coordinate_policy(neighbors),
               "rbf_greedy": lambda: greedy_policy(kernel, config["rbf_ridge"])}
    curves_array = np.stack([curves[key] for key, _ in tasks])
    traces = {"surface_keys": np.array([key for key, _ in tasks]), "seed": np.array([seed for _, seed in tasks])}
    outputs = {}
    best_by_curve = {}
    for name in config["methods"]:
        collected = []
        for key, seed in tasks:
            initial_rng = np.random.default_rng(seed)
            initial = initial_rng.choice(size, config["initial_count"], replace=False)
            policy = methods[name]()
            collected.append(episode(size, initial, cap, budgeted_oracle(curves[key], cap), policy,
                                     np.random.default_rng(seed + 100000)))
        points, losses, times = map(np.stack, zip(*collected, strict=True))
        summary, best, relative = summarize_episodes(
            curves_array, points, losses, times, config["budgets"], config["range_fraction_target"]
        )
        outputs[name] = summary
        best_by_curve[name] = relative
        for label, data in (("point", points), ("loss", losses), ("elapsed", times),
                            ("best_loss", best), ("relative_regret", relative)):
            traces[f"{name}_{label}"] = data
    np.savez_compressed(output / "trajectories.npz", **traces)
    primary = config["primary_budget"]
    pairwise = {}
    for base in ("uniform", "coordinate"):
        rbf, control = best_by_curve["rbf_greedy"][:, primary - 1], best_by_curve[base][:, primary - 1]
        pairwise[base] = {"rbf_better": int(np.sum(rbf < control)), "equal": int(np.sum(rbf == control)),
                          "control_better": int(np.sum(rbf > control))}
    n = len(tasks)
    return {"surfaces": len(curves), "episodes_per_method": n, "primary_budget": primary,
            "lookup_evaluations": n * cap * len(config["methods"]), "best_by_budget": outputs,
            "paired_primary": pairwise, "rbf_kernel_bytes": kernel.nbytes,
            "history_bytes_per_episode": cap * (np.dtype(np.intp).itemsize + 2 * np.dtype(np.float64).itemsize)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfaces", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw_config = (ROOT / "configs/experiments/E301.json").read_bytes()
    config = json.loads(raw_config)
    raw = args.surfaces.read_bytes()
    if sha(raw) != config["surfaces_sha256"]:
        parser.error("E202 surface archive hash mismatch")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['episode_seeds'][0]}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E301" / run_id
    output.mkdir(parents=True)
    meta = {"run_id": run_id, "status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": sha(raw_config), "surfaces_sha256": sha(raw), "source_run": config["source_run"],
            "device": "cpu", "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}
    write(output / "metadata.json", meta)
    start = perf_counter()
    try:
        summary = benchmark(config, raw, args.smoke, output)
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
