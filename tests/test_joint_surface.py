import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.joint_surface import JointSurface, Observation


class JointSurfaceTests(unittest.TestCase):
    def test_mixed_difference_and_state_roundtrip(self):
        base, first, second, both = np.array([[4, 4], [10, 4], [4, 10], [10, 10]], np.int8)
        axes = np.arange(2)
        for kind in ("additive", "pair", "joint", "mode"):
            with self.subTest(kind=kind):
                options = {
                    "pair": {"pairs": [(0, 1)]},
                    "joint": {"joint_width": 1.},
                    "mode": {"projection": np.full((2, 1), 2**-.5)},
                }.get(kind, {})
                model = JointSurface(2, **options)
                model.update(Observation(base, axes, both, 1.))
                model.update(Observation(base, axes, first, .6))
                ab = model.predict_delta(base, axes, both)
                a = model.predict_delta(base, axes, first)
                b = model.predict_delta(base, axes, second)
                if kind == "additive":
                    self.assertAlmostEqual(ab - a - b, 0., places=6)
                else:
                    self.assertGreater(abs(ab - a - b), 1e-3)
                self.assertAlmostEqual(model.predict_delta(first, axes, both), ab - a, places=6)
                self.assertAlmostEqual(model.predict_delta(both, axes, base), -ab, places=6)
                self.assertEqual(model.predict_delta(base, axes, base), 0.)
                clone = JointSurface(2, **options)
                clone.load_state_dict(model.state_dict())
                self.assertEqual(clone.predict_delta(base, axes, both), ab)

    def test_bounded_center_storage(self):
        empty = JointSurface(3, joint_width=.2)
        upper = empty.bytes() + 3 + 3 * (3 + 16)
        model = JointSurface(3, joint_width=.2, max_bytes=upper)
        base = np.zeros(3, np.int8)
        for point in (3, 6, 12, 15):
            model.update(Observation(base, np.arange(3), np.full(3, point, np.int8), .3))
            self.assertLessEqual(model.bytes(), upper)
        self.assertEqual(len(model.centers), 3)
        self.assertEqual(model.centers.dtype, np.int8)
        self.assertEqual(model.centers[-1, 0], 15)


if __name__ == "__main__":
    unittest.main()
