import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.multiscale_surface import MultiScaleSurface


class MultiscaleTest(unittest.TestCase):
    def test_zero_component_preserves_predictions_and_state(self):
        model = MultiScaleSurface(4, 24., .35, .05)
        origin = np.array([0, 5, 10, 15])
        axes = np.array([0, 2])
        codes = np.array([15, 12])
        model.observe(origin, axes, codes, -.1)
        before = model.rows(np.arange(4))
        model.extend(8.)
        model.extend(2.)
        np.testing.assert_array_equal(model.rows(np.arange(4)), before)
        model.observe(origin, axes, codes, -.2)
        replica = MultiScaleSurface(4, 24., .35, .05)
        replica.load_state_dict(model.state_dict())
        for test in (model, replica):
            test.replay(np.random.default_rng(0), 2)
        np.testing.assert_array_equal(model.rows(np.arange(4)), replica.rows(np.arange(4)))

    def test_replacement_replays_in_original_order(self):
        one = MultiScaleSurface(2, 24., .35, .05)
        two = MultiScaleSurface(2, 8., .35, .05)
        for s in (one, two):
            for loss in (-1., .5, -.3):
                s.observe(np.array([2, 4]), np.array([1]), np.array([12]), loss)
        one.change_width(8.)
        np.testing.assert_array_equal(one.values, two.values)
        self.assertEqual(len(one.history), 3)


if __name__=="__main__":
    unittest.main()
