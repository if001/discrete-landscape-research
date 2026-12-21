import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.full_surface import FullSurface
from landscape.surface_models import AxisSurface


class SurfaceModelTests(unittest.TestCase):
    def test_rbf_uses_the_original_updates(self):
        baseline = FullSurface(5, 12., .35, .05)
        model = AxisSurface(5, 12., .35, .05)
        origin = np.array([1, 3, 5, 7, 9], dtype=np.int16)
        axes = np.array([0, 2, 4])
        proposed = np.array([8, 5, 10], dtype=np.int16)
        for observed in (-0.25, -0.37, 0.11):
            self.assertEqual(model.observe(origin, axes, proposed, observed),
                             baseline.observe(origin, axes, proposed, observed))
            model.replay(np.random.default_rng(0), 4)
            baseline.replay(np.random.default_rng(0), 4)
        np.testing.assert_array_equal(model.values, baseline.values)

    def test_compact_models_round_trip_and_continue(self):
        origin = np.array([0, 5, 15], dtype=np.int16)
        move = np.array([3, 8], dtype=np.int16)
        axes = np.array([0, 1], dtype=np.int64)
        for kind in ("linear", "quadratic", "dct2", "dct4", "dct8", "table", "rbf"):
            with self.subTest(kind=kind):
                model = AxisSurface(3, 12., .35, .05, kind=kind)
                model.observe(origin, axes, move, -0.2)
                replica = AxisSurface(3, 12., .35, .05, kind=kind)
                replica.load_state_dict(model.state_dict())
                for surface in (model, replica):
                    surface.observe(origin, axes, move, .14)
                    surface.replay(np.random.default_rng(4), 4)
                np.testing.assert_array_equal(model.values, replica.values)
                self.assertEqual(model.predict_delta(origin, axes, move), replica.predict_delta(origin, axes, move))
                model.reset()
                self.assertEqual(model.predict_delta(origin, axes, move), 0)
                self.assertFalse(model.history)


if __name__ == "__main__":
    unittest.main()
