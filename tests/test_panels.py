import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.panels import nested_grid, three_codes


class PanelTest(unittest.TestCase):
    def test_boundary_anchor_is_retained_and_nested_slice_uses_actual_anchor(self):
        states = [three_codes(a, (-8, 7)) for a in (0, 2, -8, 7)]
        self.assertEqual(states[2], (-8, -1, 7))
        self.assertEqual(states[3], (-8, -1, 7))
        grid = np.arange(81).reshape((3,) * 4)
        np.testing.assert_array_equal(nested_grid(grid, states, (0, 2, -8, 7), 2), grid[:, :, 0, 2])


if __name__ == "__main__":
    unittest.main()
