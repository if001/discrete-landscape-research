import argparse
import hashlib
import io
import json
import os
import platform
import re
import resource
import subprocess
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import __version__ as scipy_version
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.reconstruction import spectral_features
from landscape.surrogate import evaluate_prediction, grid_kernel
from landscape.uncertainty import condition_gaussian


METHODS = ("generic", "data", "structure", "matched_transfer")
KEY = re.compile(r"s(\d+)_t(\d+)_(qk_l[01]|ffn_l[01])_(d1|d0_control)")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_surfaces(raw, config):
    splits = {seed: {} for seed in (config["source_seed"], config["tuning_seed"], config["evaluation_seed"])}
    if len(splits) != 3:
        raise ValueError("Source, tuning and evaluation seeds must be distinct")
    with np.load(io.BytesIO(raw)) as panels:
        for key in panels.files:
            seed, step, section, dataset = KEY.fullmatch(key).groups()
            shape = panels[key]
            if shape.shape != (16, 16) or not np.isfinite(shape).all():
                raise ValueError(f"Invalid reference grid: {key}")
            splits[int(seed)][(int(step), section, dataset)] = shape.ravel()
    if any(len(part) != 16 for part in splits.values()):
        raise ValueError("Expected 16 surfaces per initialization seed")
    return splits


def learned_kernels(source, basis):
    pools = defaultdict(list)
    for (step, section, dataset), truth in source.items():
        normalized = (truth - truth.mean()) / max(float(truth.std()), np.finfo(float).eps)
        coeff = basis.T @ normalized
        structure = section.split("_", 1)[0]
        pools["data", step, dataset].append(coeff ** 2)
        pools["structure", step, structure].append(coeff ** 2)
        pools["matched_transfer", step, section, dataset].append(basis @ coeff)
    covariance = {}
    for key, rows in pools.items():
        average = np.mean(rows, axis=0)
        if key[0] == "matched_transfer":
            kernel = np.outer(average, average)
        else:
            kernel = (basis * average) @ basis.T
        variance = float(kernel.diagonal().mean())
        if variance <= 0:
            raise ValueError(f"Degenerate source prior: {key}")
        covariance[key] = kernel / variance
    return covariance


def model_covariances(source, config):
    basis = spectral_features(16, "cosine")[:, : config["basis_count"]]
    learned = learned_kernels(source, basis)
    generic = grid_kernel((16, 16), config["length_scale"], 0)
    mixed = {
        (group, weight): (1 - weight) * generic + weight * covariance
        for group, covariance in learned.items() for weight in config["blend_weights"]
    }

    def lookup(method, condition, weight):
        step, section, dataset = condition
        if method == "generic":
            return generic
        if method == "data":
            return mixed[("data", step, dataset), weight]
        if method == "structure":
            return mixed[("structure", step, section.split("_", 1)[0]), weight]
        return mixed[("matched_transfer", step, section, dataset), weight]

    return lookup, {"generic": generic.nbytes, "learned_cache": sum(x.nbytes for x in mixed.values())}


def choose_settings(tuning, masks, config, covariance, directory):
    settings = {}
    with (directory / "validation.jsonl").open("x", buffering=1) as log:
        for method, budget in product(METHODS, config["budgets"]):
            candidates = []
            weights = [0] if method == "generic" else config["blend_weights"]
            for weight, ridge in product(weights, config["ridges"]):
                scores = []
                for (condition, truth), permutation in product(tuning.items(), masks.values()):
                    observed, held = permutation[:budget], permutation[budget:]
                    prediction, _ = condition_gaussian(covariance(method, condition, weight), observed, truth[observed], ridge)
                    rmse = float(np.sqrt(np.mean((prediction[held] - truth[held]) ** 2)))
                    scale = float(truth[held].std())
                    scores.append(rmse / scale if scale else rmse)
                row = {"method": method, "budget": budget, "weight": weight,
                       "ridge": ridge, "validation_nrmse": float(np.mean(scores))}
                log.write(json.dumps(row, allow_nan=False) + "\n")
                candidates.append(row)
            settings[method, budget] = min(candidates, key=lambda row: row["validation_nrmse"])
    return settings


def assess(tests, masks, settings, config, covariance, directory):
    results = defaultdict(list)
    factors = {
        budget: float(t.ppf((1 + config["nominal_coverage"]) / 2, df=budget - 1))
        for budget in config["budgets"]
    }
    with (directory / "evaluations.jsonl").open("x", buffering=1) as log:
        for (condition, truth), (mask_seed, permutation) in product(tests.items(), masks.items()):
            for (method, budget), settings_row in settings.items():
                observed, held = permutation[:budget], permutation[budget:]
                kernel = covariance(method, condition, settings_row["weight"])
                start = perf_counter()
                prediction, sigma = condition_gaussian(kernel, observed, truth[observed], settings_row["ridge"])
                elapsed = perf_counter() - start
                scores = evaluate_prediction(truth, prediction, observed, (16, 16), config["low_fraction"])
                half_width = factors[budget] * sigma[held]
                width = float(2 * half_width.mean())
                norm = float(truth[held].std())
                row = {
                    "method": method, "budget": budget, "surface": condition, "mask_seed": mask_seed,
                    "interval_coverage": float(np.mean(np.abs(prediction[held] - truth[held]) <= half_width)),
                    "interval_width": width, "normalized_width": width / norm if norm else None,
                    "fit_predict_seconds": elapsed, **scores,
                }
                log.write(json.dumps(row, allow_nan=False) + "\n")
                results[method, budget].append(row)
    return results


def aggregate(rows):
    names = ("rmse", "nrmse", "rank_correlation", "low_loss_recall", "regret", "observed_only_regret",
             "interval_coverage", "interval_width", "normalized_width", "fit_predict_seconds")
    return {"cases": len(rows), **{
        name: float(np.mean(values)) if values else None
        for name in names for values in [[row[name] for row in rows if row[name] is not None]]
    }}


def run(config, raw, output):
    parts = read_surfaces(raw, config)
    source, tuning, tests = (parts[config[k]] for k in ("source_seed", "tuning_seed", "evaluation_seed"))
    covariance, memory = model_covariances(source, config)
    tuning_masks = {seed: np.random.default_rng(seed).permutation(256) for seed in config["tuning_masks"]}
    evaluation_masks = {seed: np.random.default_rng(seed).permutation(256) for seed in config["evaluation_masks"]}
    np.savez_compressed(output / "masks.npz", **{f"tune_{s}": v for s, v in tuning_masks.items()},
                        **{f"test_{s}": v for s, v in evaluation_masks.items()})
    settings = choose_settings(tuning, tuning_masks, config, covariance, output)
    results = assess(tests, evaluation_masks, settings, config, covariance, output)
    primary = config["primary_budget"]
    return {
        "source_surfaces": len(source), "tuning_surfaces": len(tuning), "evaluation_surfaces": len(tests),
        "nominal_coverage": config["nominal_coverage"], "covariance_bytes": memory,
        "evaluation_cases": sum(map(len, results.values())),
        "results": {method: {budget: {"selection": settings[method, budget], **aggregate(results[method, budget])}
                              for budget in config["budgets"]} for method in METHODS},
        "primary_by_dataset": {
            method: {d: aggregate([row for row in results[method, primary] if row["surface"][2] == d])
                     for d in ("d1", "d0_control")} for method in METHODS
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfaces", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw_config = (ROOT / "configs/experiments/E204.json").read_bytes()
    config = json.loads(raw_config)
    raw = args.surfaces.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != config["surface_sha256"]:
        parser.error("E202 surfaces SHA-256 mismatch")
    if args.smoke:
        config.update(budgets=[config["primary_budget"]], tuning_masks=[20511],
                      evaluation_masks=[20521], ridges=[0.001], blend_weights=[0.25])
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['evaluation_masks'][0]}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E204" / run_id
    output.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(), "smoke": args.smoke,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": hashlib.sha256(raw_config).hexdigest(), "source_run": config["surface_run"],
        "source_surface_sha256": digest, "device": "cpu", "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy_version, "platform": platform.platform(),
        "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS"),
    }
    write_json(output / "metadata.json", metadata)
    start = perf_counter()
    try:
        summary = run(config, raw, output)
        write_json(output / "summary.json", {
            **summary, "elapsed_seconds": perf_counter() - start, "transformer_forward_calls": 0,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
        metadata["status"] = "completed"
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        raise
    finally:
        metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "metadata.json", metadata)
    print(output.resolve())


if __name__ == "__main__":
    main()
