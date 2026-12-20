import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.full_surface import FullSurface


class FullSurfaceTest(unittest.TestCase):
    def test_difference_fit_preserves_unobserved_axes_and_replays(self):
        origin = np.array([4, 6, 10, 3], dtype=np.int8)
        axes = np.array([0, 2])
        chosen = np.array([12, 3], dtype=np.int8)
        model = FullSurface(4, width=12, rate=0.35, damping=0.05)
        old, pairs = model.terms(origin, axes, chosen)
        self.assertEqual(model.predict(axes, old, chosen, pairs), 0.0)
        model.observe(origin, axes, chosen, -0.45)
        before = model.predict(axes, old, chosen, pairs)
        self.assertLess(before, 0.0)
        model.replay(np.random.default_rng(0), 1)
        self.assertLess(model.predict(axes, old, chosen, pairs), before)
        np.testing.assert_array_equal(model.values[[1, 3]], 0.0)
        self.assertEqual(len(model.history), 1)

    def test_pair_term_uses_the_other_axis_context(self):
        model = FullSurface(4, width=4, rate=0.35, damping=0.05, pair_weight=0.25)
        origin = np.array([0, 0, 0, 0], dtype=np.int8)
        axes = np.array([0, 1])
        codes = np.array([15, 15], dtype=np.int8)
        model.observe(origin, axes, codes, -0.2)
        self.assertEqual(list(model.pairs), [0])
        single, change = np.array([0]), np.array([15], dtype=np.int8)
        old, terms = model.terms(origin, single, change)
        one = model.predict(single, old, change, terms)
        origin[1] = 7
        old, terms = model.terms(origin, single, change)
        self.assertNotEqual(one, model.predict(single, old, change, terms))


if __name__ == "__main__":
    unittest.main()
