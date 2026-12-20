import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.panels import nested_grid, three_codes
from landscape.coarsen import coarse_episode, screening_points


class PanelTest(unittest.TestCase):
    def test_boundary_anchor_is_retained_and_nested_slice_uses_actual_anchor(self):
        states = [three_codes(a, (-8, 7)) for a in (0, 2, -8, 7)]
        self.assertEqual(states[2], (-8, -1, 7))
        self.assertEqual(states[3], (-8, -1, 7))
        grid = np.arange(81).reshape((3,) * 4)
        np.testing.assert_array_equal(nested_grid(grid, states, (0, 2, -8, 7), 2), grid[:, :, 0, 2])

    def test_marginal_contexts_count_unique_screening_and_search_queries(self):
        states = [(-1, 0, 1)] * 4
        anchor = (0, 0, 0, 0)
        measured = []

        def loss(point):
            self.assertNotIn(point, measured)
            measured.append(point)
            return float(np.dot(point, [4, 3, 2, 1]))

        result = coarse_episode(states, anchor, 16, loss, "marginal_two", 2, 12, 1e-6)
        self.assertEqual(result["retained"], (0, 1))
        self.assertEqual(measured[:9], list(screening_points(states, anchor)))
        self.assertEqual(measured, result["points"])
        self.assertEqual(len(measured), 16)


if __name__ == "__main__":
    unittest.main()
