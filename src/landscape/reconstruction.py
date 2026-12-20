import json
from collections import defaultdict
from itertools import product
from time import perf_counter

import numpy as np

from landscape.surrogate import evaluate_prediction


def spectral_features(size, family):
    """Return real, unit-norm non-DC columns sorted by frequency radius."""
    n = np.arange(size)
    vectors = [(0, np.ones(size) / np.sqrt(size))]
    if family == "cosine":
        vectors.extend((k, np.sqrt(2 / size) * np.cos(np.pi * (n + 0.5) * k / size)) for k in range(1, size))
    elif family == "fourier":
        for k in range(1, (size + 1) // 2):
            phase = 2 * np.pi * n * k / size
            vectors.extend([(k, np.sqrt(2 / size) * np.cos(phase)), (k, np.sqrt(2 / size) * np.sin(phase))])
        if size % 2 == 0:
            vectors.append((size // 2, (-1.0) ** n / np.sqrt(size)))
    else:
        raise ValueError(f"Unknown spectral family: {family}")
    columns = [(a**2 + b**2, np.outer(x, y).ravel()) for (a, x), (b, y) in product(vectors, repeat=2) if a or b]
    columns.sort(key=lambda item: item[0])
    return np.stack([column for _, column in columns], axis=1)


def fit_columns(features, observed, values, ridge):
    samples = features[observed]
    average = samples.mean(axis=0)
    design = samples - average
    target = values - values.mean()
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    coefficients = np.linalg.solve(gram, design.T @ target)
    return values.mean() + (features - average) @ coefficients


def sparse_cosine(features, observed, values, count, ridge):
    samples = features[observed]
    samples = samples - samples.mean(axis=0)
    norms = np.linalg.norm(samples, axis=0)
    normalized = samples / np.maximum(norms, 1e-12)
    remaining = np.ones(samples.shape[1], dtype=bool)
    selected = []
    residual = values - values.mean()
    prediction = np.full(features.shape[0], values.mean())
    for _ in range(min(count, len(values) - 1, samples.shape[1])):
        index = int(np.argmax(np.where(remaining, np.abs(normalized.T @ residual), -1)))
        selected.append(index)
        remaining[index] = False
        prediction = fit_columns(features[:, selected], observed, values, ridge)
        residual = values - prediction[observed]
    return prediction


def compare_reconstructions(config, surfaces, directory, methods):
    """Tune on separate surfaces, then score predictions on hidden points."""
    shape = next(iter(surfaces.values())).shape
    if any(grid.shape != shape for grid in surfaces.values()):
        raise ValueError("All reconstruction surfaces must have the same shape")
    size = int(np.prod(shape))
    tuning, testing = {}, {}
    for key, grid in surfaces.items():
        seed = int(key.split("_", 1)[0][1:])
        (tuning if seed in config["tuning_seeds"] else testing)[key] = grid.ravel()
    if not tuning or not testing or set(tuning) & set(testing):
        raise ValueError("Expected disjoint, nonempty tuning and evaluation surfaces")
    masks = {
        mask: np.random.default_rng(mask).permutation(size)
        for mask in config["tuning_masks"] + config["evaluation_masks"]
    }
    np.savez_compressed(directory / "masks.npz", **{str(k): v for k, v in masks.items()})
    choices = {}
    with (directory / "tuning.jsonl").open("x", buffering=1) as log:
        for (method, (candidates, fit)), budget in product(methods.items(), config["budgets"]):
            trials = []
            for parameters in candidates:
                errors = []
                for truth, mask in product(tuning.values(), config["tuning_masks"]):
                    obs, held = masks[mask][:budget], masks[mask][budget:]
                    pred = fit(obs, truth[obs], parameters)
                    rmse = np.sqrt(np.mean((pred[held] - truth[held])**2))
                    scale = float(truth[held].std())
                    errors.append(rmse / scale if scale else rmse)
                record = {"method": method, "budget": budget, "parameters": parameters, "validation_nrmse": float(np.mean(errors))}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                trials.append(record)
            choices[method, budget] = min(trials, key=lambda row: row["validation_nrmse"])
    result = defaultdict(list)
    with (directory / "evaluations.jsonl").open("x", buffering=1) as log:
        for (key, truth), mask in product(testing.items(), config["evaluation_masks"]):
            for (method, budget), parameters in choices.items():
                obs = masks[mask][:budget]
                start = perf_counter()
                prediction = methods[method][1](obs, truth[obs], parameters["parameters"])
                elapsed = perf_counter() - start
                row = evaluate_prediction(truth, prediction, obs, shape, config["low_fraction"])
                row.update(surface=key, mask=mask, method=method, budget=budget, fit_predict_seconds=elapsed)
                result[method, budget].append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
    metrics = ("rmse", "nrmse", "rank_correlation", "low_loss_recall", "regret", "observed_only_regret", "fit_predict_seconds")
    return {
        "tuning_surfaces": len(tuning), "testing_surfaces": len(testing),
        "evaluation_cases": sum(map(len, result.values())),
        "results": {method: {
            budget: {"cases": len(result[method, budget]), "choice": choices[method, budget],
                     **{metric: float(np.mean(values)) if values else None
                        for metric in metrics
                        for values in [[row[metric] for row in result[method, budget] if row[metric] is not None]]}}
            for budget in config["budgets"]} for method in methods},
    }
