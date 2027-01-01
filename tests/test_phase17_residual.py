import unittest

import torch

from lowbit_learning.state_transition import fine_residual_transition, narrow_fine_residual


class ResidualTest(unittest.TestCase):
    def test_signed_pulse_and_clamp(self):
        for mode, factor, dtype in (("F32-residual", 1, torch.float32), ("Q-residual", 16, torch.int8)):
            q = torch.tensor([0, 0, 110, -125, 5], dtype=torch.int8)
            c = (torch.tensor([3.5, -3.5, 3.75, -3.75, -.5]) * factor).to(dtype)
            x = torch.tensor([.75, -.75, .75, -.75, .5])
            obs = {}
            res = fine_residual_transition(q, x, torch.Generator().manual_seed(21), (-128, 112), c, 16, mode, observations=obs)
            self.assertEqual(res.tolist(), [16, -16, 112, -128, 5])
            torch.testing.assert_close(c.float() / factor, torch.tensor([.25, -.25, 0., 0., 0.]))
            self.assertEqual(int(obs["cancelled_count"]), 1)
            self.assertEqual(int(obs["pulse_clamp_count"]), 2)
            self.assertEqual(int(obs["threshold_count"]), 4)

    def test_narrowing_keeps_potential(self):
        for factor, dtype in ((1, torch.float32), (16, torch.int8)):
            q = torch.tensor([-126, 0, 3], dtype=torch.int8)
            c = (torch.tensor([-3.5, 1.5, -1.5]) * factor).to(dtype)
            updated, pending, lost, clamped = narrow_fine_residual(q, c, (-128, 112), 16, 4, factor)
            torch.testing.assert_close(q.float()*4*factor + c.float()*16,
                                       updated.float()*4*factor + pending.float()*4 + lost.float())
            self.assertEqual(clamped.tolist(), [True, False, False])

    def test_rounding_mean_and_variance(self):
        n = 100_000
        for x in (.33, -.33):
            c = torch.zeros(n, dtype=torch.int8)
            q = torch.zeros_like(c)
            fine_residual_transition(q, torch.full((n,),x), torch.Generator().manual_seed(33),
                                     (-128, 112), c, 16, "Q-residual")
            rounded = c.float() / 16
            self.assertLess(abs(rounded.mean().item() - x), .001)
            part = abs(x) * 16 % 1
            self.assertLess(abs(rounded.var().item() - part*(1-part)/256), .00002)
