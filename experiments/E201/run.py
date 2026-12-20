import argparse
import hashlib
import io
import json
import platform
import subprocess
import sys
import uuid
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.surrogate import evaluate_prediction, grid_kernel, predict_grid


METRICS = (
    "rmse", "nrmse", "edge_nrmse", "interior_nrmse", "rank_correlation",
    "low_loss_recall", "regret", "observed_only_regret", "fit_predict_seconds",
)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_surfaces(archive, run_id, seeds, steps, sections):
    surfaces = {}
    for seed, step, section in product(seeds, steps, sections):
        member = f"{run_id}/seed-{seed}/step-{step}/{section}.npz"
        with np.load(io.BytesIO(archive.read(member))) as source:
            for condition in ("d1", "d0_control"):
                grid = (source[f"{condition}_a"] + source[f"{condition}_b"]) / 2
                if grid.shape != (16, 16) or not np.isfinite(grid).all():
                    raise ValueError(f"Invalid E105 grid: {member} {condition}")
                surfaces[seed, step, section, condition] = grid.reshape(-1)
    return surfaces


def tune(kernels, tuning, masks, config, output):
    choices = {}
    for method, budget in product(config["periodic_weights"], config["budgets"]):
        validation_scores = []
        for length_scale, ridge in product(config["length_scales"], config["ridges"]):
            kernel = kernels[method, length_scale]
            scores = []
            for truth, permutation in product(tuning.values(), masks.values()):
                observed = permutation[:budget]
                prediction = predict_grid(kernel, observed, truth[observed], ridge)
                held_out = permutation[budget:]
                rmse = float(np.sqrt(np.mean((prediction[held_out] - truth[held_out]) ** 2)))
                scale = float(truth[held_out].std())
                scores.append(rmse / scale if scale else rmse)
            validation_scores.append({
                "length_scale": length_scale, "ridge": ridge,
                "mean_validation_error": float(np.mean(scores)), "validation_cases": len(scores),
            })
        choices[method, budget] = min(validation_scores, key=lambda row: row["mean_validation_error"])
        for row in validation_scores:
            output.write(json.dumps({"method": method, "budget": budget, **row}, allow_nan=False) + "\n")
    return choices


def aggregate(rows):
    return {
        "cases": len(rows),
        **{
            metric: {
                "mean": float(np.mean(values)) if values else None,
                "median": float(np.median(values)) if values else None,
            }
            for metric in METRICS
            for values in [[row[metric] for row in rows if row[metric] is not None]]
        },
    }


def evaluate(kernels, chosen, surfaces, masks, config, output):
    rows = defaultdict(list)
    trace = output / "evaluations.jsonl"
    with trace.open("x", buffering=1) as stream:
        for (seed, step, section, condition), truth in surfaces.items():
            for mask_seed, permutation in masks.items():
                for (method, budget), parameters in chosen.items():
                    observed = permutation[:budget]
                    kernel = kernels[method, parameters["length_scale"]]
                    start = perf_counter()
                    prediction = predict_grid(kernel, observed, truth[observed], parameters["ridge"])
                    elapsed = perf_counter() - start
                    result = evaluate_prediction(truth, prediction, observed, (16, 16), config["low_loss_fraction"])
                    row = {"seed": seed, "step": step, "section": section, "dataset": condition,
                           "mask_seed": mask_seed, "method": method, "budget": budget,
                           "fit_predict_seconds": elapsed, **result}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    rows[method, budget].append(row)
    return rows


def run(config, archive, directory):
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        tuning = read_surfaces(
            bundle, config["source_run"], config["tuning_seeds"], config["tuning_steps"], config["sections"]
        )
        testing = read_surfaces(
            bundle, config["source_run"], config["evaluation_seeds"], config["evaluation_steps"], config["sections"]
        )
    if set(tuning) & set(testing):
        raise ValueError("Tuning and evaluation surfaces overlap")
    tuning_masks = {
        seed: np.random.default_rng(seed).permutation(256) for seed in config["tuning_mask_seeds"]
    }
    test_masks = {
        seed: np.random.default_rng(seed).permutation(256) for seed in config["evaluation_mask_seeds"]
    }
    np.savez_compressed(
        directory / "masks.npz",
        **{f"tuning_{seed}": mask for seed, mask in tuning_masks.items()},
        **{f"evaluation_{seed}": mask for seed, mask in test_masks.items()},
    )
    kernels = {
        (method, length_scale): grid_kernel((16, 16), length_scale, weight)
        for method, weight in config["periodic_weights"].items()
        for length_scale in config["length_scales"]
    }
    with (directory / "validation.jsonl").open("x", buffering=1) as trace:
        choices = tune(kernels, tuning, tuning_masks, config, trace)
    selected = {
        method: {budget: choices[method, budget] for budget in config["budgets"]}
        for method in config["periodic_weights"]
    }
    save_setup = {
        "selected": selected, "tuning_surfaces": len(tuning), "evaluation_surfaces": len(testing),
        "tuning_masks": len(tuning_masks), "evaluation_masks": len(test_masks),
        "kernel_cache_bytes": sum(kernel.nbytes for kernel in kernels.values()),
        "bytes_per_kernel": next(iter(kernels.values())).nbytes,
    }
    write_json(directory / "selection.json", save_setup)
    del tuning
    results = evaluate(kernels, choices, testing, test_masks, config, directory)
    primary = config["primary_budget"]
    return {
        **save_setup, "primary_budget": primary,
        "evaluation_cases": sum(len(rows) for rows in results.values()),
        "by_budget": {
            method: {budget: aggregate(results[method, budget]) for budget in config["budgets"]}
            for method in config["periodic_weights"]
        },
        "primary_by_stage_and_dataset": {
            method: {
                f"{stage}_{data}": aggregate([
                    row for row in results[method, primary]
                    if row["dataset"] == data and (row["step"] == 0) == (stage == "initial")
                ])
                for stage, data in product(("initial", "trained"), ("d1", "d0_control"))
                if any(row["dataset"] == data and (row["step"] == 0) == (stage == "initial")
                       for row in results[method, primary])
            }
            for method in config["periodic_weights"] if (method, primary) in results
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = ROOT / "configs/experiments/E201.json"
    raw_config = config_path.read_bytes()
    config = json.loads(raw_config)
    archive = args.source_archive.read_bytes()
    source_hash = hashlib.sha256(archive).hexdigest()
    if source_hash != config["source_archive_sha256"]:
        parser.error("Source SHA-256 does not match the E105 experiment archive")
    if args.smoke:
        config.update(tuning_steps=[100], evaluation_steps=[200], evaluation_seeds=[1],
                      tuning_mask_seeds=[20101], evaluation_mask_seeds=[20201],
                      budgets=[config["primary_budget"]], sections=["same_matrix"],
                      length_scales=[1.5, 3.0], ridges=[0.001])
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['evaluation_mask_seeds'][0]}_{uuid.uuid4().hex[:8]}"
    directory = args.output_root / "E201" / run_id
    directory.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(), "smoke": args.smoke,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "source_run": config["source_run"], "source_archive_sha256": source_hash,
        "device": "cpu", "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
    }
    write_json(directory / "metadata.json", metadata)
    start = perf_counter()
    try:
        summary = run(config, archive, directory)
        summary["elapsed_seconds"] = perf_counter() - start
        summary["transformer_forward_calls"] = 0
        write_json(directory / "summary.json", summary)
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
