import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.persistent_surface import RidgeStatistics, SequentialKernel, code_features


class PersistentSurfaceTest(unittest.TestCase):
    def test_append_matches_batch_and_ignores_duplicates(self):
        distance = np.arange(6)[:, None] - np.arange(6)[None, :]
        kernel = np.exp(-(distance ** 2) / 8)
        points = [0, 3, 5]
        values = np.array([4.1, 2.4, 5.2])
        surface = SequentialKernel(kernel, 0.01)
        for point, value in zip(points, values, strict=True):
            surface.add(point, value)
        surface.add(points[-1], values[-1])
        target = values.mean() + kernel[:, points] @ np.linalg.solve(
            kernel[np.ix_(points, points)] + 0.01 * np.eye(len(points)), values - values.mean()
        )
        np.testing.assert_allclose(surface.predict(list(range(6))), target)
        self.assertEqual(len(surface.values), 3)
        with self.assertRaises(ValueError):
            surface.add(points[-1], 0.0)

    def test_sufficient_statistics_and_anchored_features(self):
        codes = [[0, 0], [1, 0], [0, 2], [1, 2]]
        features = code_features(codes, [(0, 1)])
        np.testing.assert_array_equal(features[0], np.zeros(8))
        np.testing.assert_array_equal(features[:, 4:].sum(axis=1), [0, 0, 0, 1])
        values = np.array([0.0, 0.4, -0.1, 0.6])
        surface = RidgeStatistics(features.shape[1], 0.02)
        surface.add(features[:3], values[:3])
        surface.add(features[3:], values[3:])
        expected = np.linalg.solve(features.T @ features + 0.02 * np.eye(features.shape[1]), features.T @ values)
        np.testing.assert_allclose(surface.coefficients(), expected)


if __name__ == "__main__":
    unittest.main()
