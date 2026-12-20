import numpy as np


def condition_gaussian(kernel, observed, values, ridge):
    """Universal kriging with a constant mean and a fitted global variance scale."""
    observed_kernel = kernel[np.ix_(observed, observed)]
    observed_kernel.flat[::len(observed) + 1] += ridge
    cross = kernel[:, observed]
    ones = np.ones(len(observed))
    solved = np.linalg.solve(observed_kernel, np.column_stack((values, ones, cross.T)))
    inverse_y, inverse_one, inverse_cross = solved[:, 0], solved[:, 1], solved[:, 2:]
    mean_precision = ones @ inverse_one
    intercept = (ones @ inverse_y) / mean_precision
    weights = inverse_y - intercept * inverse_one
    posterior_mean = intercept + cross @ weights
    amplitude = max(float((values - intercept) @ weights) / (len(values) - 1), 0.0)
    variance = kernel.diagonal() - np.einsum("ij,ji->i", cross, inverse_cross)
    variance += (1 - cross @ inverse_one) ** 2 / mean_precision
    posterior_std = np.sqrt(np.maximum(variance, 0) * amplitude)
    return posterior_mean, posterior_std
