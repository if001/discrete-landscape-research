from itertools import product

import numpy as np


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
