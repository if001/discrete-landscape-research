"""Sparse loss-difference observations for a surface over every INT4 axis."""

import numpy as np


class FullSurface:
    def __init__(self, axes, width, rate, damping, pair_weight=0.0, *, coordinates=None):
        coordinates = np.arange(16) if coordinates is None else np.asarray(coordinates)
        self.values = np.zeros((axes, len(coordinates)), dtype=np.float32)
        distance = coordinates[:, None] - coordinates[None, :]
        self.kernel = np.exp(-(distance ** 2) / (2 * width**2)).astype(np.float32)
        self.rate = rate
        self.damping = damping
        self.pair_weight = pair_weight
        self.pairs = {}
        self.history = []
        self.changed_rows = set()

    def terms(self, origin, axes, codes, admit_pairs=False):
        old = origin[axes]
        if not self.pair_weight:
            return old, {}
        moves = dict(zip(map(int, axes), map(int, codes), strict=True))
        pairs = {}
        for first in {i - i % 2 for i in moves}:
            second = first + 1
            if second >= len(origin):
                continue
            if first not in self.pairs and not (admit_pairs and first in moves and second in moves):
                continue
            a, b = int(origin[first]), int(origin[second])
            pairs[first] = (a, b, moves.get(first, a), moves.get(second, b))
        return old, pairs

    def predict(self, axes, old, codes, pairs):
        delta = self.values[axes, codes].sum(dtype=np.float64) - self.values[axes, old].sum(dtype=np.float64)
        for first, (a, b, c, d) in pairs.items():
            prediction = self.pairs.get(first)
            if prediction is not None:
                delta += prediction[c, d] - prediction[a, b]
        return float(delta)

    def update(self, observation):
        axes, old, codes, pairs, actual = observation
        residual = actual - self.predict(axes, old, codes, pairs)
        norm = float(np.sum(2.0 - 2.0*self.kernel[old, codes], dtype=np.float64))
        norm += self.pair_weight * sum(2.0 - 2.0*self.kernel[a, c] * self.kernel[b, d]
                                       for a, b, c, d in pairs.values())
        amount = self.rate * residual / (norm + self.damping)
        self.values[axes] += amount * (self.kernel[codes] - self.kernel[old])
        self.changed_rows.update(map(int, axes))
        for first, (a, b, c, d) in pairs.items():
            row = self.pairs.setdefault(first, np.zeros(self.kernel.shape, dtype=np.float32))
            row += (amount*self.pair_weight) * (np.outer(self.kernel[c], self.kernel[d])
                                               - np.outer(self.kernel[a], self.kernel[b]))
        return float(residual)

    def observe(self, origin, axes, codes, actual):
        old, pairs = self.terms(origin, axes, codes, admit_pairs=True)
        record = axes, old, codes, pairs, actual
        self.history.append(record)
        return self.update(record)

    def replay(self, rng, count):
        if self.history:
            for pick in rng.integers(len(self.history), size=min(count, len(self.history))):
                self.update(self.history[int(pick)])

    def reset(self):
        if self.changed_rows:
            self.values[list(self.changed_rows)] = 0
        self.changed_rows.clear()
        self.pairs.clear()
        self.history.clear()

    def bytes(self):
        return self.values.nbytes + self.kernel.nbytes + sum(table.nbytes for table in self.pairs.values()) + sum(
            axes.nbytes + old.nbytes + codes.nbytes + len(pairs)*40 + 8
            for axes, old, codes, pairs, _ in self.history
        )
