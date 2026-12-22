import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.energy_proposals import choose, distribution_metrics, log_probabilities, temperature


class GibbsTests(unittest.TestCase):
    def test_finite_probabilities_with_extreme_offsets(self):
        energies = np.array([-1000., 0., 1000.])
        self.assertAlmostEqual(np.exp(log_probabilities(energies, .001)).sum(), 1.)
        np.testing.assert_allclose(np.exp(log_probabilities(energies, .001, .3)), [.8, .1, .1])
        np.testing.assert_allclose(log_probabilities(np.zeros(3), 1.), -np.log(3))
        self.assertEqual(temperature(np.zeros(3), 1.), 1e-8)

    def test_selection_has_no_duplicate_queries(self):
        for policy in ("minimum", "uniform", "gibbs", "gibbs-mix"):
            values = np.arange(16)
            indices = choose(values, 8, policy, np.random.default_rng(42))
            self.assertEqual(len(set(indices)), 8)
        self.assertEqual(distribution_metrics(values, values, 1.)["jensen_shannon"], 0.)
