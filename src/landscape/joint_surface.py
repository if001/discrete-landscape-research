"""Bounded, nonperiodic loss-difference fields on the INT4 code lattice."""

from dataclasses import dataclass

import numpy as np

from landscape.surface_models import basis_for


@dataclass(frozen=True)
class Observation:
    """A measured loss difference from a base code vector to a sparse candidate."""

    base: np.ndarray
    axes: np.ndarray
    codes: np.ndarray
    delta: float


def directions(size, rank, rng, blocks=None):
    """Generate unit-norm sign directions across all axes or within a block."""
    if blocks is None:
        return (rng.choice((-1., 1.), size=(size, rank)) / np.sqrt(size)).astype(np.float32)
    matrix = np.zeros((size, rank), dtype=np.float32)
    for i in range(rank):
        block = blocks[i % len(blocks)]
        matrix[block, i] = rng.choice((-1., 1.), size=len(block)) / np.sqrt(len(block))
    return matrix


class JointSurface:
    """An additive field with one optional joint kernel or finite feature map.

    States use zero-based INT4 indices, so their normalized coordinates are
    code / 7.5 - 1. An observation is applied once and is not retained as replay.
    A bounded kernel keeps the most recent distinct centers.
    """

    def __init__(self, size, *, additive="rbf", pairs=(), projection=None, projection_width=None,
                 projection_centers=8, joint_width=None, center_limit=512, max_bytes=None,
                 rate=.35, damping=.05, coupling=1., additive_width=12.):
        self.size = size
        self.rate, self.damping, self.coupling = rate, damping, coupling
        coordinates = np.arange(16, dtype=np.float32)
        self.kernel = np.exp(-((coordinates[:, None] - coordinates)**2) / (2 * additive_width**2))
        self.additive = additive
        self.linear = basis_for("linear", 16)[:, 0]
        self.values = np.zeros((size, {"rbf": 16, "linear": 1, "none": 0}[additive]), np.float32)
        self.pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        self.pair_tables = np.zeros((len(self.pairs), 16, 16), np.float32)
        self.pair_kernel = self.kernel - self.kernel.mean(0) - self.kernel.mean(1)[:, None] + self.kernel.mean()
        self.projection = np.asarray(projection, dtype=np.float32) if projection is not None else np.empty((size, 0), np.float32)
        if self.projection.shape[0] != size:
            raise ValueError("Projection and code dimension differ")
        self.projection_width = projection_width
        self.knots = np.linspace(-2., 2., projection_centers, dtype=np.float32) if projection_width else np.empty(0, np.float32)
        self.mode_weights = np.zeros((self.projection.shape[1], len(self.knots) or 1), dtype=np.float32)
        self.joint_width = joint_width
        self.centers = np.empty((0, size), np.int8)
        self.weights = np.empty(0, np.float64)
        self.cached_base = np.empty(0, np.int8)
        self.cached_squared = np.empty(0, np.int64)
        self.cached_projection = np.empty(0, np.float32)
        self.center_limit = center_limit
        if max_bytes is not None:
            cache_bytes = size + 4 * self.projection.shape[1] if joint_width is not None or self.projection.size else 0
            remaining = max_bytes - self.bytes() - cache_bytes
            if remaining < 0:
                raise ValueError("Fixed field state exceeds the logical state budget")
            self.center_limit = min(center_limit, remaining // (size + 16))
        if joint_width is not None and self.center_limit < 2:
            raise ValueError("The joint kernel requires room for at least two centers")

    def _mode_features(self, coordinates):
        if self.projection_width is None:
            return coordinates[:, None]**2
        return np.exp(-((coordinates[:, None] - self.knots) / self.projection_width)**2 / 2)

    def _prepare_base(self, base):
        if np.array_equal(self.cached_base, base):
            return
        self.cached_base = base.copy()
        if self.joint_width is not None:
            differences = base - self.centers
            self.cached_squared = np.einsum("ij,ij->i", differences, differences, dtype=np.int64)
        if self.projection.size:
            self.cached_projection = (base.astype(np.float32) / 7.5 - 1) @ self.projection

    def _kernel_values(self, base, axes, codes):
        self._prepare_base(base)
        old_squared = self.cached_squared
        previous = (base[axes] - self.centers[:, axes]).astype(np.int32)
        moved = (codes - self.centers[:, axes]).astype(np.int32)
        change = np.sum(moved**2 - previous**2, axis=1)
        scale = 2 * (7.5 * self.joint_width)**2
        nearest = np.minimum(old_squared, old_squared + change)
        magnitude = np.exp(-nearest / scale) * -np.expm1(-np.abs(change) / scale)
        return -np.sign(change) * magnitude

    def _components(self, base, axes, codes):
        old = base[axes]
        prediction, norm = 0., 0.
        if self.additive == "rbf":
            prediction = float(np.sum(self.values[axes, codes] - self.values[axes, old], dtype=np.float64))
            norm = float(np.sum(2 - 2 * self.kernel[old, codes], dtype=np.float64))
        elif self.additive == "linear":
            difference = self.linear[codes] - self.linear[old]
            prediction = float(self.values[axes, 0] @ difference)
            norm = float(difference @ difference)

        pair_indices = np.empty(0, np.intp)
        pair_changes = None
        mode_change = None
        if len(self.pairs):
            pair_indices = np.flatnonzero(np.isin(self.pairs, axes).any(axis=1))
            left, right = self.pairs[pair_indices].T
            candidate = base.copy()
            candidate[axes] = codes
            a, b, c, d = base[left], base[right], candidate[left], candidate[right]
            tables = self.pair_tables
            prediction += float(np.sum(tables[pair_indices, c, d] - tables[pair_indices, a, b], dtype=np.float64))
            pair = self.pair_kernel
            distances = pair[c, c] * pair[d, d] + pair[a, a] * pair[b, b] - 2 * pair[a, c] * pair[b, d]
            norm += self.coupling * float(np.sum(distances, dtype=np.float64))
            pair_changes = (a, b, c, d)
        if self.projection.shape[1]:
            self._prepare_base(base)
            before = self.cached_projection
            after = before + ((codes.astype(np.float32) - old) / 7.5) @ self.projection[axes]
            mode_change = self._mode_features(after) - self._mode_features(before)
            prediction += float(np.sum(self.mode_weights * mode_change, dtype=np.float64))
            norm += self.coupling * float(np.sum(mode_change**2, dtype=np.float64))
        if self.joint_width is not None:
            prediction += float(self._kernel_values(base, axes, codes) @ self.weights)
            squared = np.sum((codes.astype(np.float64) - old)**2)
            norm -= 2 * self.coupling * np.expm1(-squared / (2 * (7.5 * self.joint_width)**2))
        return prediction, norm, pair_indices, pair_changes, mode_change

    def predict_delta(self, base, axes, codes):
        return self._components(base, axes, codes)[0]

    def update(self, observation):
        base, axes, codes = observation.base, observation.axes, observation.codes
        if not len(axes) or np.array_equal(base[axes], codes):
            return observation.delta
        components = self._components(base, axes, codes)
        prediction, norm = components[:2]
        residual = observation.delta - prediction
        amount = self.rate * residual / (max(norm, 0.) + self.damping)
        self._apply_update(observation, components, amount)
        return residual

    def _apply_update(self, observation, components, amount):
        base, axes, codes = observation.base, observation.axes, observation.codes
        _, _, pairs, changes, modes = components
        old = base[axes]
        if self.additive == "rbf":
            self.values[axes] += amount * (self.kernel[codes] - self.kernel[old])
        elif self.additive == "linear":
            self.values[axes, 0] += amount * (self.linear[codes] - self.linear[old])
        if changes is not None:
            a, b, c, d = changes
            pair = self.pair_kernel
            difference = pair[c, :, None] * pair[d, None, :] - pair[a, :, None] * pair[b, None, :]
            self.pair_tables[pairs] += self.coupling * amount * difference
        if modes is not None:
            self.mode_weights += self.coupling * amount * modes
        if self.joint_width is not None and amount:
            candidate = base.copy()
            candidate[axes] = codes
            for point, coefficient in ((base, -amount), (candidate, amount)):
                self._append_center(point, coefficient * self.coupling)

    def _append_center(self, point, coefficient):
        matches = np.flatnonzero(np.all(self.centers == point, axis=1))
        if len(matches):
            self.weights[matches[0]] += coefficient
            return
        keep = self.center_limit - 1
        self.centers = np.concatenate((self.centers[-keep:], point[None, :]))
        self.weights = np.append(self.weights[-keep:], coefficient)
        difference = self.cached_base - point
        self.cached_squared = np.append(self.cached_squared[-keep:], np.sum(difference.astype(np.int64)**2))

    def _arrays(self):
        return ("kernel", "linear", "values", "pairs", "pair_kernel", "pair_tables",
                "projection", "knots", "mode_weights", "centers", "weights",
                "cached_base", "cached_squared", "cached_projection")

    def bytes(self):
        return sum(getattr(self, name).nbytes for name in self._arrays())

    def state_dict(self):
        return {name: getattr(self, name).copy() for name in self._arrays()}

    def load_state_dict(self, state):
        for name in self._arrays():
            setattr(self, name, state[name].copy())
