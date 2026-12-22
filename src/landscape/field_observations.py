"""Joint residual updates across additive and distance-dependent field components."""

import numpy as np

from landscape.joint_surface import JointSurface


class MultiScaleField:
    """An additive reference plus joint kernels with one residual and denominator."""

    def __init__(self, dimension, widths, capacity, *, rate=.35, damping_ratio=.05):
        self.dimension = dimension
        self.widths = tuple(widths)
        self.capacity = capacity
        self.rate = rate
        self.damping_ratio = damping_ratio
        self.parts = {}
        self.additive = JointSurface(dimension)
        self.kernel_capacity = (capacity - self.additive.bytes()) // max(len(widths), 1)
        if self.kernel_capacity <= 0:
            raise ValueError("State budget does not fit the additive field")

    def add(self, index):
        if index not in self.parts:
            self.parts[index] = JointSurface(
                self.dimension, additive="none", joint_width=self.widths[index],
                coupling=1 / len(self.widths), max_bytes=self.kernel_capacity)

    def activate(self, indices):
        active = set(indices)
        self.parts = {i: part for i, part in self.parts.items() if i in active}
        for index in indices:
            self.add(index)

    def _fields(self):
        return [self.additive, *self.parts.values()]

    def predict_delta(self, base, axes, codes):
        return sum(part.predict_delta(base, axes, codes) for part in self._fields())

    def update(self, observation):
        fields = self._fields()
        terms = [part._components(observation.base, observation.axes, observation.codes) for part in fields]
        residual = observation.delta - sum(row[0] for row in terms)
        norm = sum(row[1] for row in terms)
        if norm <= np.finfo(float).eps:
            return residual, [0.] * len(fields)
        amount = self.rate * residual / (norm * (1 + self.damping_ratio))
        effects = []
        for part, row in zip(fields, terms, strict=True):
            part._apply_update(observation, row, amount)
            effects.append(part.predict_delta(observation.base, observation.axes, observation.codes) - row[0])
        return residual, effects

    def bytes(self):
        return sum(part.bytes() for part in self._fields())

    def state_dict(self):
        return {"additive": self.additive.state_dict(), "parts": {i: p.state_dict() for i, p in self.parts.items()}}

    def load_state_dict(self, state):
        self.additive.load_state_dict(state["additive"])
        self.activate(state["parts"])
        for index, part in self.parts.items():
            part.load_state_dict(state["parts"][index])
