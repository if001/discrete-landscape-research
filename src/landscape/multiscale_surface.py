"""Gaussian components that can be added without changing existing predictions."""

import numpy as np

from landscape.surface_models import AxisSurface


def gaussian(width, distance):
    return np.exp(-(distance**2)/(2 * width**2)).astype(np.float32)


class MultiScaleSurface(AxisSurface):
    def __init__(self, axes, width, rate, damping, *, normalized=False):
        super().__init__(axes, width, rate, damping)
        self.widths = [width]
        self.components = [self.values]
        self.kernels = [self.kernel]
        coordinates = np.arange(self.values.shape[1])
        self.distance = coordinates[:, None] - coordinates[None, :]
        self.initial_damping = damping
        self.normalized = normalized
        self.gains = [1.]
        self.component_contributions = np.zeros(1, dtype=np.float64)
        self.adjust_damping()

    def adjust_damping(self):
        i, j = np.triu_indices(len(self.distance), k=1)
        if self.normalized:
            mean = sum(g * (2. - 2.*k[i, j]) for g, k in zip(self.gains, self.kernels, strict=True)) / sum(self.gains)
            ref = 2. - 2.*gaussian(12., self.distance)[i, j]
            self.damping = self.initial_damping * float(np.median(mean) / np.median(ref))

    def extend(self, width):
        self.widths.append(width)
        self.components.append(np.zeros_like(self.values))
        self.kernels.append(gaussian(width, self.distance))
        self.gains.append(1.)
        self.component_contributions = np.r_[self.component_contributions, 0.]
        self.adjust_damping()

    def change_width(self, width):
        """Replay every measured observation from scratch with the replacement width."""
        self.widths = [width]
        self.kernels = [gaussian(width, self.distance)]
        self.kernel = self.kernels[0]
        self.components = [self.values]
        self.gains = [1.]
        self.component_contributions = np.zeros(1, dtype=np.float64)
        self.values.fill(0)
        self.adjust_damping()
        for observation in self.history:
            self.update(observation)

    def rows(self, indices):
        return sum(component[indices] for component in self.components)

    def predict(self, axes, old, codes, pairs):
        return float(sum(component[axes, codes].sum(dtype=np.float64) - component[axes, old].sum(dtype=np.float64)
                         for component in self.components))

    def update(self, observation):
        axes, old, codes, pairs, actual = observation
        error = actual - self.predict(axes, old, codes, pairs)
        weights = np.asarray(self.gains) / sum(self.gains)
        norm = sum(w * np.sum(2. - 2.*k[old, codes], dtype=np.float64)
                   for w,k in zip(weights, self.kernels, strict=True))
        amount = self.rate*error / (norm + self.damping)
        for i, (component, kernel, weight) in enumerate(zip(self.components, self.kernels, weights, strict=True)):
            component[axes] += weight * amount * (kernel[codes] - kernel[old])
            self.component_contributions[i] += abs(weight*amount)
        self.changed_rows.update(map(int, axes))
        return float(error)

    def state_dict(self):
        state = super().state_dict()
        state.update({f"component_{i}": value.copy() for i,value in enumerate(self.components[1:], 1)})
        state["widths"] = np.asarray(self.widths)
        state["gains"] = np.asarray(self.gains)
        state["component_contributions"] = self.component_contributions.copy()
        return state

    def load_state_dict(self, state):
        self.widths = list(map(float, state["widths"]))
        self.kernels = [gaussian(width, self.distance) for width in self.widths]
        self.kernel = self.kernels[0]
        self.components = [self.values] + [state[f"component_{i}"].copy() for i in range(1, len(self.widths))]
        self.gains = list(map(float, state["gains"]))
        self.component_contributions = state["component_contributions"].copy()
        self.adjust_damping()
        super().load_state_dict(state)

    def bytes(self):
        return super().bytes() + sum(c.nbytes + k.nbytes for c,k in zip(self.components[1:], self.kernels[1:], strict=True))
