from itertools import product

import numpy as np

from landscape.reconstruction import fit_columns


def contrast_basis(dimensions):
    """Orthonormal three-level tensor contrasts grouped by interacting axes."""
    levels = (
        np.ones(3) / np.sqrt(3),
        np.array([-1., 0., 1.]) / np.sqrt(2),
        np.array([1., -2., 1.]) / np.sqrt(6),
    )
    index = [(tuple(i for i, val in enumerate(terms) if val), terms)
             for terms in product(range(3), repeat=dimensions) if any(terms)]
    index.sort(key=lambda item: (len(item[0]), item[0], item[1]))
    columns = []
    axes = []
    for interacting, terms in index:
        column = np.ones(1)
        for contrast in terms:
            column = np.kron(column, levels[contrast])
        columns.append(column)
        axes.append(interacting)
    return np.column_stack(columns), axes


def rank1_pairs(features, axes, observed, values, ridge):
    """Fit through degree two and truncate each 2×2 pair coefficient matrix."""
    prediction = fit_columns(features, observed, values, ridge)
    coefficients = features.T @ prediction
    groups = sorted({term for term in axes if len(term) == 2})
    for pair in groups:
        subset = [i for i, term in enumerate(axes) if term == pair]
        left, singular, right = np.linalg.svd(coefficients[subset].reshape(2, 2), full_matrices=False)
        coefficients[subset] = (singular[0] * np.outer(left[:, 0], right[0])).ravel()
    centered = features @ coefficients
    return values.mean() + centered - centered[observed].mean()
