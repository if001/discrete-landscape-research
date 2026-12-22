"""Selection under a Gibbs distribution on a finite, enumerated candidate set."""

import numpy as np


def temperature(energies, factor, *, lower=1e-8, upper=8.):
    values = np.asarray(energies, float)
    gaps = values - np.min(values)
    gaps = gaps[gaps > 0]
    return float(np.clip(factor * np.median(gaps), lower, upper)) if len(gaps) else lower


def log_probabilities(energies, temp, exploration=0.):
    values = np.asarray(energies, float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Finite candidate energies are required")
    if not np.isfinite(temp) or temp <= 0 or not 0 <= exploration <= 1:
        raise ValueError("Temperature and exploration fraction are out of range")
    log_weights = -(values - values.min()) / temp
    result = log_weights - np.log(np.exp(log_weights).sum())
    if exploration == 1:
        return np.full(len(values), -np.log(len(values)))
    if exploration:
        result = np.logaddexp(result + np.log1p(-exploration), np.log(exploration / len(values)))
    return result


def choose(energies, count, selection, rng, factor=1., exploration=.2):
    """Sample distinct candidates without replacing earlier draws."""
    values = np.asarray(energies)
    if not 0 < count <= len(values):
        raise ValueError("The budget must fit the finite candidate pool")
    if selection == "minimum":
        return np.argsort(values, kind="stable")[:count]
    if selection == "uniform":
        return rng.choice(len(values), count, replace=False)
    if selection in ("gibbs", "gibbs-mix"):
        log_weights = log_probabilities(values, temperature(values, factor), exploration if selection == "gibbs-mix" else 0.)
        return np.argsort(-(log_weights + rng.gumbel(size=len(values))), kind="stable")[:count]
    raise ValueError(f"Unknown selection policy: {selection}")


def distribution_metrics(prediction, truth, temp):
    p = np.exp(log_probabilities(prediction, temp))
    q = np.exp(log_probabilities(truth, temp))
    mix = (p + q) * .5
    pm, qm = p > 0, q > 0
    js = .5 * (np.sum(p[pm] * np.log(p[pm] / mix[pm])) + np.sum(q[qm] * np.log(q[qm] / mix[qm])))
    low = truth <= np.quantile(truth, .1)
    return {"temperature": temp, "jensen_shannon": float(js), "low_loss_mass": float(p[low].sum()),
            "true_low_loss_mass": float(q[low].sum()), "low_loss_states": int(low.sum())}
