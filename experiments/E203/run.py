import argparse
import hashlib
import io
import json
import os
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
from landscape.reconstruction import compare_reconstructions, fit_columns, spectral_features
from landscape.surrogate import grid_kernel, predict_grid


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def choose_band(features, observed, values, bands, ridge):
    scores = []
    for band in bands:
        fold_errors = []
        for i, point in enumerate(observed):
            keep = np.arange(len(observed)) != i
            prediction = fit_columns(features[:, :band], observed[keep], values[keep], ridge)
            fold_errors.append((prediction[point] - values[i]) ** 2)
        scores.append(float(np.mean(fold_errors)))
    return bands[int(np.argmin(scores))]


def methods_for(config, size):
    features = spectral_features(size, "cosine")
    small, wide = config["low_band"], max(config["bands"])
    baseline = grid_kernel((size, size), config["rbf_length"], 0)
    residual_kernels = {length: grid_kernel((size, size), length, 0) for length in config["residual_lengths"]}

    def expand(obs, val, p):
        band = choose_band(features, obs, val, config["bands"], p[0])
        return fit_columns(features[:, :band], obs, val, p[0])

    def local_residual(obs, val, p):
        low = fit_columns(features[:, :small], obs, val, p[0])
        return low + predict_grid(residual_kernels[p[1]], obs, val - low[obs], p[2])

    return {
        "rbf": ([(config["rbf_ridge"],)], lambda obs, val, p: predict_grid(baseline, obs, val, p[0])),
        "fixed_low": ([(r,) for r in config["ridges"]], lambda obs, val, p: fit_columns(features[:, :small], obs, val, p[0])),
        "fixed_wide": ([(r,) for r in config["ridges"]], lambda obs, val, p: fit_columns(features[:, :wide], obs, val, p[0])),
        "expand": ([(r,) for r in config["ridges"]], expand),
        "local_residual": (list(product(config["ridges"], config["residual_lengths"], config["residual_ridges"])), local_residual),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfaces", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw = (ROOT / "configs/experiments/E203.json").read_bytes()
    config = json.loads(raw)
    data = args.surfaces.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != config["surface_sha256"]:
        parser.error("E202 surfaces SHA-256 mismatch")
    with np.load(io.BytesIO(data)) as archive:
        surfaces = {key: archive[key] for key in archive.files}
    if len(surfaces) != 48 or any(x.shape != (16, 16) or not np.isfinite(x).all() for x in surfaces.values()):
        raise ValueError("Expected the 48 finite 16×16 E202 surfaces")
    if args.smoke:
        surfaces = {k: v for k, v in surfaces.items() if k in ("s0_t200_qk_l0_d1", "s1_t200_qk_l0_d1")}
        config.update(budgets=[8], tuning_masks=[20411], evaluation_masks=[20421])
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['evaluation_masks'][0]}_{uuid.uuid4().hex[:8]}"
    directory = args.output_root / "E203" / run_id
    directory.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(), "smoke": args.smoke,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": hashlib.sha256(raw).hexdigest(), "source_run": config["surface_run"],
        "source_surface_sha256": digest, "device": "cpu", "python": platform.python_version(),
        "numpy": np.__version__, "platform": platform.platform(), "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS"),
    }
    write_json(directory / "metadata.json", metadata)
    start = perf_counter()
    try:
        result = compare_reconstructions(config, surfaces, directory, methods_for(config, 16))
        write_json(directory / "summary.json", {
            **result, "elapsed_seconds": perf_counter() - start, "transformer_forward_calls": 0,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
        metadata["status"] = "completed"
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        raise
    finally:
        metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(directory / "metadata.json", metadata)
    print(directory.resolve())


if __name__ == "__main__":
    main()
