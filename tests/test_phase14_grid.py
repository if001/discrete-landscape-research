import unittest

import torch

from lowbit_learning.lm.learning import Learner


class GridTest(unittest.TestCase):
    def test_equal_endpoints_and_initial_decode_for_both_arms(self):
        model = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
        device = torch.device("cpu")
        base = Learner(model, 558, "D-counter-rms", .05, device, minimum_code_rms=.0003)
        discrete = Learner(model, 558, "D-counter-rms", .8, device, finer_matrix_grid=True, minimum_code_rms=.0003)
        qat = Learner(model, 558, "R1", .0003, device, finer_matrix_grid=True)
        for name, q in discrete.codes.q.items():
            bounds = discrete.tensor_bounds.get(name, (-8, 7))
            for old, new in zip((-8, 7), bounds, strict=True):
                self.assertEqual(base.scales[name] * old, discrete.scales[name] * new)
            self.assertGreaterEqual(int(q.min()), bounds[0])
            self.assertLessEqual(int(q.max()), bounds[1])
        x = torch.arange(8).view(1, -1)
        torch.testing.assert_close(qat.logits(x), discrete.logits(x), atol=0., rtol=0.)
        self.assertLess(discrete.initial_grid_errors["finer_int8_rmse"],
                        discrete.initial_grid_errors["fixed_int4_rmse"])


if __name__ == "__main__":
    unittest.main()
