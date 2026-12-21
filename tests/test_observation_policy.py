import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.observation_policy import bounded_move, direction_summary


class DirectionTest(unittest.TestCase):
    def test_clipping_discards_unchanged_codes(self):
        origin = np.array([0, 2, 15])
        ix, codes = bounded_move(origin,np.arange(3),np.array([-2, -5, 1]),16)
        np.testing.assert_array_equal(ix,[1])
        np.testing.assert_array_equal(codes,[0])

    def test_realized_directions_distinguish_antithetic_and_orthogonal(self):
        origin = np.full(4,8)
        axes = np.arange(4)
        a,b,c = [bounded_move(origin,axes,d,16) for d in (np.ones(4),-np.ones(4),np.array([1,-1,1,-1]))]
        self.assertEqual(direction_summary(origin,[a,b])["rank"],1)
        self.assertEqual(direction_summary(origin,[a,c])["rank"],2)


if __name__=="__main__":
    unittest.main()
