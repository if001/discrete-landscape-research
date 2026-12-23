import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.uncertainty import BatchNoise


class BatchNoiseTests(unittest.TestCase):
    def test_repeated_noise_is_group_local_fixed_size_and_restorable(self):
        noise = BatchNoise(3, .1)
        weights = noise.components(np.array([0, 2]), np.array([2., 1.]), 3)
        np.testing.assert_allclose(weights, [.8, 0., .2])
        before = noise.state_dict()
        for _ in range(100):
            noise.observe(weights, [.4, -.4])
        after = noise.state_dict()
        self.assertEqual(sum(a.nbytes for a in before.values()), sum(a.nbytes for a in after.values()))
        self.assertGreater(noise.predict(weights), .01)
        self.assertAlmostEqual(noise.predict(np.array([0, 1, 0])), .01)
        resumed = BatchNoise(3, 10.)
        resumed.load_state_dict(after)
        np.testing.assert_equal(resumed.state_dict(), after)
        resumed.observe(weights, [.2, -.1])
        noise.observe(weights, [-.1, .2])
        np.testing.assert_equal(resumed.state_dict(), noise.state_dict())
