import math

import numpy as np


def grid_kernel(shape, length_scale, periodic_weight):
    """Positive semidefinite Gaussian kernels on code distance and circular chord distance."""
    coordinates = np.indices(shape).reshape(len(shape), -1).T
    delta = coordinates[:, None, :] - coordinates[None, :, :]
    distance = np.sum(delta**2, axis=-1)
    period = np.asarray(shape)
    chord = np.sin(np.pi * delta / period) / np.sin(np.pi / period)
    periodic_distance = np.sum(chord**2, axis=-1)
    ordinary = np.exp(-distance / (2 * length_scale**2))
    circular = np.exp(-periodic_distance / (2 * length_scale**2))
    return (1 - periodic_weight) * ordinary + periodic_weight * circular


def predict_grid(kernel, observed, values, ridge):
    """Fit and predict using only the values supplied at the observed positions."""
    mean = values.mean()
    gram = kernel[np.ix_(observed, observed)]
    gram.flat[::len(observed) + 1] += ridge
    coefficients = np.linalg.solve(gram, values - mean)
    return mean + kernel[:, observed] @ coefficients


def _ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def _rank_correlation(truth, prediction):
    first, second = _ranks(truth), _ranks(prediction)
    if first.std() == 0 or second.std() == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def evaluate_prediction(truth, prediction, observed, shape, low_fraction):
    """Score held-out values after predictions are fixed."""
    held_out = np.ones(truth.size, dtype=bool)
    held_out[observed] = False
    actual, predicted = truth[held_out], prediction[held_out]
    squared_error = (actual - predicted) ** 2
    rmse = float(np.sqrt(squared_error.mean()))
    scale = float(actual.std())
    k = max(1, math.ceil(low_fraction * len(actual)))
    cutoff = np.partition(actual, k - 1)[k - 1]
    low_truth = actual <= cutoff
    predicted_top = np.argsort(predicted, kind="stable")[:k]
    proposed = prediction.copy()
    proposed[observed] = truth[observed]
    chosen = int(proposed.argmin())
    best_observed = float(truth[observed].min())
    optimum = float(truth.min())
    coordinates = np.indices(shape).reshape(len(shape), -1)
    edge = ((coordinates == 0) | (coordinates == np.asarray(shape)[:, None] - 1)).any(axis=0)[held_out]
    return {
        "rmse": rmse, "nrmse": rmse / scale if scale else None,
        "edge_nrmse": float(np.sqrt(squared_error[edge].mean()) / scale) if scale and edge.any() else None,
        "interior_nrmse": float(np.sqrt(squared_error[~edge].mean()) / scale) if scale and (~edge).any() else None,
        "rank_correlation": _rank_correlation(actual, predicted),
        "low_loss_recall": float(low_truth[predicted_top].sum() / low_truth.sum()),
        "regret": float(truth[chosen] - optimum), "observed_only_regret": best_observed - optimum,
        "chosen_index": chosen, "chosen_was_observed": bool(not held_out[chosen]),
    }
