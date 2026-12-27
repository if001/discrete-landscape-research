from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from lowbit_learning.signals import nearest_probability, symmetric_gradient, update_signal


class SignalTest(unittest.TestCase):
    def test_ternary_and_zero_scale(self):
        source = torch.tensor([-2., -.3, 0., 1.2, 2.])
        torch.testing.assert_close(symmetric_gradient(source, 2), torch.tensor([-2., 0., 0., 2., 2.]))
        zeros = torch.zeros(3)
        torch.testing.assert_close(symmetric_gradient(zeros, 4), zeros)

    def test_probabilities_direction_and_ties(self):
        source = torch.tensor([.1, .125, .4, -.8, -2., 0.])
        values = [0, .25, .5, 1]
        expected = torch.tensor([0., 0., .5, 1., 1., 0.])
        torch.testing.assert_close(nearest_probability(source.abs().clamp_max(1), values), expected)
        options = {"signal": "prob", "levels": values}
        torch.testing.assert_close(update_signal(source, 1., 1., options), -source.sign() * expected)
        torch.testing.assert_close(update_signal(source, 1., 100., {"signal": "sign", "probability": .25}),
                                   -.25 * source.sign())


if __name__ == "__main__":
    unittest.main()
