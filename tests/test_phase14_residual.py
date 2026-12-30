import unittest
from copy import deepcopy

import torch

from lowbit_learning.lm.learning import Learner
from lowbit_learning.state_transition import residual_transition
from lowbit_learning.strength import continuous_rms_delta, rms_displacement


class ResidualTest(unittest.TestCase):
    def test_signed_conservation_and_boundary(self):
        q = torch.tensor([0, 0, 7, -8], dtype=torch.int8)
        c = torch.tensor([3.75, -3.75, 0., 0.])
        a = c.clone()
        d = torch.tensor([.5, -.5, 5., -5.])
        after = residual_transition(q, d, (-8, 7), c)
        torch.testing.assert_close(after, torch.tensor([1, -1, 7, -8], dtype=torch.int8))
        torch.testing.assert_close(c, torch.tensor([.25, -.25, 0., 0.]))
        torch.testing.assert_close(4 * (after - q)[:2] + c[:2] - a[:2], d[:2])

    def test_continuous_update_is_same_expected_code_displacement(self):
        gradient = torch.tensor([0., 1., -1., 10.])
        continuous, _ = continuous_rms_delta(gradient, 0.01, 2.0, .0003)
        d, _ = rms_displacement(gradient, 0.01, 2.0, .0003)
        torch.testing.assert_close(continuous, d.clamp(-1, 1) * 0.0025)

    def check_replay(self, device):
        spec = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
        x = torch.arange(8).view(1, -1)
        for method in ("RMS-continuous", "RMS-QAT", "RMS-residual"):
            with self.subTest(method=method, device=device):
                active, restored = (Learner(spec, 557, method, .05, device, minimum_code_rms=.0003)
                                    for _ in range(2))
                active.step(x, x + 1, 8, 1, .05)
                restored.restore(deepcopy(active.state()))
                active.step(x, x + 1, 8, 1, .05, True)
                restored.step(x, x + 1, 8, 1, .05, True)
                torch.testing.assert_close(active.logits(x.to(device)), restored.logits(x.to(device)), rtol=0, atol=0)

    def test_cpu_diagnostic_checkpoint_replay(self):
        self.check_replay(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_diagnostic_checkpoint_replay(self):
        self.check_replay(torch.device("cuda"))


if __name__ == "__main__":
    unittest.main()
