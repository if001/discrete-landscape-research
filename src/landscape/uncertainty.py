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


class BatchNoise:
    """Fixed group statistics from repeated observations of the same move."""

    def __init__(self, groups, initial_std):
        if groups < 1 or initial_std <= 0:
            raise ValueError("Positive group count and prior scale are required")
        self.mass = np.ones(groups, dtype=np.float64)
        self.noise = np.full(groups, initial_std**2, dtype=np.float64)

    @staticmethod
    def components(group_ids, displacement, count):
        mass = np.bincount(group_ids, weights=np.square(displacement), minlength=count)
        total = mass.sum()
        if total <= 0:
            raise ValueError("A move must have nonzero displacement")
        return mass / total

    def predict(self, weights):
        # Approximate variance of a single future batch, not a posterior variance.
        return float(weights @ (self.noise / self.mass))

    def observe(self, weights, deltas):
        items = np.asarray(deltas, dtype=float)
        if len(items) > 1:
            self.mass += weights
            self.noise += weights * items.var(ddof=1)

    def state_dict(self):
        return {"mass": self.mass.copy(), "noise": self.noise.copy()}

    def load_state_dict(self, data):
        for name in ("mass", "noise"):
            values = np.asarray(data[name], dtype=float)
            current = getattr(self, name)
            if values.shape != current.shape or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid noise state: {name}")
            if name == "mass" and (values == 0).any():
                raise ValueError("Noise mass must be positive")
            current[:] = values
