"""Incremental loss models used in fixed-grid and changing-context experiments."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


class SequentialKernel:
    """Append distinct, deterministic observations to a regularized kernel fit."""

    def __init__(self, kernel, ridge):
        self.kernel = kernel
        self.ridge = ridge
        self.values = {}
        self.factor = np.empty((0, 0), dtype=float)

    def add(self, point, loss):
        if point in self.values:
            if self.values[point] != loss:
                raise ValueError("Conflicting loss for an already observed state")
            return
        known = list(self.values)
        cross = self.kernel[point, known]
        row = solve_triangular(self.factor, cross, lower=True) if known else cross
        diagonal = self.kernel[point, point] + self.ridge - row @ row
        if diagonal <= 0.0:
            raise ValueError("Kernel plus regularization is not positive definite")
        factor = np.zeros((len(known) + 1,) * 2, dtype=float)
        factor[:-1, :-1] = self.factor
        factor[-1, :-1] = row
        factor[-1, -1] = np.sqrt(diagonal)
        self.factor = factor
        self.values[point] = loss

    def predict(self, points):
        if not self.values:
            return np.zeros(len(points), dtype=float)
        observed = list(self.values)
        losses = np.asarray(list(self.values.values()))
        mean = losses.mean()
        coefficients = cho_solve((self.factor, True), losses - mean)
        return mean + self.kernel[np.ix_(points, observed)] @ coefficients

    @property
    def state_bytes(self):
        return self.factor.nbytes + 16 * len(self.values)


class RidgeStatistics:
    """A small ridge model that retains the sufficient statistics of all rows."""

    def __init__(self, features, ridge):
        self.gram = np.eye(features, dtype=float) * ridge
        self.target = np.zeros(features, dtype=float)

    def add(self, features, targets):
        self.gram += features.T @ features
        self.target += features.T @ targets

    def coefficients(self):
        return cho_solve(cho_factor(self.gram), self.target)

    @property
    def state_bytes(self):
        return self.gram.nbytes + self.target.nbytes


def code_features(states, pairs=()):
    """Anchor slot 0 is the reference for each three-state axis."""
    states = np.asarray(states)
    active = states[..., None] == np.arange(1, 3)
    columns = [active.reshape(len(states), -1)]
    if pairs:
        left, right = np.asarray(pairs).T
        shapes = active[:, left, :, None] & active[:, right, None, :]
        columns.append(shapes.reshape(len(states), -1))
    return np.concatenate(columns, axis=1).astype(float)
