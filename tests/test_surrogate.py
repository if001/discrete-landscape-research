import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.surrogate import evaluate_prediction, grid_kernel, predict_grid
from landscape.uncertainty import condition_gaussian


class SurrogateTest(unittest.TestCase):
    def test_boundary_changes_wrap_but_preserves_normal_step(self):
        ordinary = grid_kernel((4, 4), 1.2, 0)
        periodic = grid_kernel((4, 4), 1.2, 1)
        self.assertAlmostEqual(ordinary[0, 1], periodic[0, 1])
        self.assertAlmostEqual(periodic[0, 1], periodic[0, 3])
        self.assertLess(ordinary[0, 3], periodic[0, 3])
        np.testing.assert_allclose(grid_kernel((4, 4), 1.2, 0.5), (ordinary + periodic) / 2)

    def test_scoring_excludes_observed_errors_and_uses_true_observed_values_for_choice(self):
        truth = np.array([0.0, 2.0, 3.0, 4.0])
        observed = np.array([0])
        prediction = np.array([100.0, 2.0, 3.0, 4.0])
        result = evaluate_prediction(truth, prediction, observed, (2, 2), 0.1)
        self.assertEqual(result["rmse"], 0)
        self.assertEqual(result["low_loss_recall"], 1)
        self.assertEqual(result["chosen_index"], 0)
        self.assertEqual(result["regret"], 0)
        constant = predict_grid(grid_kernel((2, 2), 1, 0), observed, truth[observed], 1e-3)
        np.testing.assert_array_equal(constant, np.zeros(4))

    def test_gaussian_prediction_is_equivariant_to_loss_offset_and_scale(self):
        kernel = grid_kernel((4, 4), 2, 0)
        observed = np.array([0, 1, 4, 5])
        values = np.array([0.5, 0.8, 0.2, 0.6])
        mean, std = condition_gaussian(kernel, observed, values, 1e-6)
        mean2, std2 = condition_gaussian(kernel, observed, 3 * values + 4, 1e-6)
        np.testing.assert_allclose(mean[observed], values, atol=1e-4)
        np.testing.assert_allclose(mean2, 3 * mean + 4)
        np.testing.assert_allclose(std2, 3 * std)
        self.assertGreater(std[-1], max(std[observed]))


if __name__ == "__main__":
    unittest.main()
