"""Additive surfaces with comparable normalized loss-difference updates."""

import numpy as np

from landscape.full_surface import FullSurface


def basis_for(kind, levels):
    x = np.linspace(-1., 1., levels)
    if kind == "linear":
        return x[:, None].astype(np.float32)
    if kind == "quadratic":
        return np.column_stack((x, x*x - (x*x).mean())).astype(np.float32)
    if kind.startswith("dct"):
        count = int(kind.removeprefix("dct"))
        if not 0 < count < levels:
            raise ValueError("DCT basis must omit the constant and fit the grid")
        return (np.sqrt(2 / levels) * np.cos(np.pi / levels * (np.arange(levels)[:, None] + .5)
                                            * np.arange(1, count + 1))).astype(np.float32)
    if kind in {"rbf", "table"}:
        return None
    raise ValueError(f"Unknown surface representation: {kind}")


class AxisSurface(FullSurface):
    """An additive RBF, code table, or compact axis-wise feature model."""

    def __init__(self, axes, width, rate, damping, *, kind="rbf", coordinates=None, normalized=False):
        super().__init__(axes, width, rate, damping, coordinates=coordinates)
        self.kind = kind
        levels = self.values.shape[1]
        self.features = basis_for(kind, levels)
        if kind == "table":
            self.kernel = np.eye(levels, dtype=np.float32)
        if self.features is not None:
            self.values = np.zeros((axes, self.features.shape[1]), dtype=np.float32)
        if normalized:
            ref = np.exp(-((np.arange(levels)[:, None] - np.arange(levels)[None, :])**2) / (2 * 12.0**2))
            i, j = np.triu_indices(levels, k=1)
            if self.features is None:
                norm = 2.0 - 2.0*self.kernel[i, j]
            else:
                norm = ((self.features[i] - self.features[j])**2).sum(axis=1)
            self.damping *= float(np.median(norm) / np.median(2.0 - 2.0*ref[i, j]))

    def rows(self, indices):
        values = self.values[indices]
        return values if self.features is None else values @ self.features.T

    def predict_delta(self, origin, axes, codes):
        return self.predict(axes, origin[axes], codes, {})

    def predict(self, axes, old, codes, pairs):
        if self.features is None:
            return super().predict(axes, old, codes, pairs)
        return float(np.sum(self.values[axes] * (self.features[codes] - self.features[old]), dtype=np.float64))

    def update(self, observation):
        if self.features is None:
            return super().update(observation)
        axes, old, codes, pairs, actual = observation
        features = self.features[codes] - self.features[old]
        error = actual - self.predict(axes, old, codes, pairs)
        norm = np.sum(features**2, dtype=np.float64)
        self.values[axes] += (self.rate * error / (norm + self.damping)) * features
        self.changed_rows.update(map(int, axes))
        return float(error)

    def state_dict(self):
        lengths = [len(record[0]) for record in self.history]
        state = {"coefficients": self.values.copy(), "offsets": np.r_[0, np.cumsum(lengths, dtype=np.int64)],
                 "actual": np.asarray([record[-1] for record in self.history], dtype=np.float64),
                 "changed_rows": np.asarray(sorted(self.changed_rows), dtype=np.int64)}
        for col, key, dtype in ((0, "axes", np.int64), (1, "old", np.int16), (2, "new", np.int16)):
            state[key] = (np.concatenate([record[col] for record in self.history]).astype(dtype) if lengths
                          else np.empty(0, dtype=dtype))
        return state

    def load_state_dict(self, state):
        self.values[:] = state["coefficients"]
        self.changed_rows = set(map(int, state["changed_rows"]))
        self.history = [(state["axes"][i:j], state["old"][i:j], state["new"][i:j], {}, float(y))
                        for i, j, y in zip(state["offsets"][:-1], state["offsets"][1:], state["actual"], strict=True)]

    def bytes(self):
        return super().bytes() + (self.features.nbytes if self.features is not None else 0)
