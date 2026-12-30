import math
import unittest
from copy import deepcopy

import torch

from lowbit_learning.lm.learning import Learner
from lowbit_learning.state_transition import transition
from lowbit_learning.strength import rms_displacement


class StrengthTest(unittest.TestCase):
    def test_rms_direction_scale_and_floor(self):
        gradient = torch.tensor([0., 1., -2., 3.])
        left, rms = rms_displacement(gradient, 0.5, 0.2, 1e-4)
        right, _ = rms_displacement(gradient, 2., 0.2, 1e-4)
        torch.testing.assert_close(left, right)
        torch.testing.assert_close(left.sign(), -gradient.sign())
        self.assertAlmostEqual(float(left.square().mean().sqrt()), .2)
        self.assertAlmostEqual(rms.item(), math.sqrt(14), places=6)
        tiny = gradient * 1e-8
        found, _ = rms_displacement(tiny, 0.5, 0.2, 1e-4)
        torch.testing.assert_close(found, -tiny * 4000)
        zero, _ = rms_displacement(torch.zeros_like(gradient), 0.5, 0.2, 1e-4)
        self.assertTrue(torch.equal(zero, torch.zeros_like(gradient)))

    def test_observed_transition_preserves_codes_counter_and_rng(self):
        q = torch.tensor([0, 0, 7, -8], dtype=torch.int8)
        a = torch.tensor([-2, 3, 0, 0], dtype=torch.int8)
        b = a.clone()
        d = torch.ones_like(q, dtype=torch.float32)
        r, s = (torch.Generator().manual_seed(8) for _ in range(2))
        obs = {}
        with_obs = transition(q, d, r, (-8, 7), "counter", a, observations=obs)
        default = transition(q, d, s, (-8, 7), "counter", b)
        self.assertTrue(torch.equal(with_obs, default))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(s.get_state(), r.get_state()))
        self.assertEqual({k: int(v) for k, v in obs.items()},
                         {"evidence_count": 4, "cancelled_count": 1, "threshold_count": 1, "boundary_discard_count": 1})

    def test_adaptive_checkpoint_resumes_diagnostic_and_codes(self):
        spec = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
        def get_learner():
            return Learner(spec, 552, "D-counter-rms", .2, torch.device("cpu"),
                           minimum_code_rms=.0003, counter_diagnostics=True)
        active, resumed = get_learner(), get_learner()
        x = torch.arange(8).view(1, -1)
        active.step(x, x + 1, 8, 1, .2)
        resumed.restore(deepcopy(active.state()))
        a = active.step(x, x + 1, 8, 1, .2, diagnostic=True)
        b = resumed.step(x, x + 1, 8, 1, .2, diagnostic=True)
        self.assertEqual(a, b)
        for name, q in active.codes.q.items():
            self.assertTrue(torch.equal(q, resumed.codes.q[name]))
            self.assertEqual(sum(a[1][name]["counter_histogram"]), q.numel())


if __name__ == "__main__":
    unittest.main()
