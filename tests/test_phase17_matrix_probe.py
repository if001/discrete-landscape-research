import unittest
from copy import deepcopy

import torch

from lowbit_learning.lm.learning import Learner


class MatrixProbeTest(unittest.TestCase):
    def check_arms(self, device):
        torch.set_num_threads(2)
        seed, rate = 5480, .05
        model = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
        opts = dict(finer_matrix_grid=True, minimum_code_rms=.0003, counter_diagnostics=True,
                    matrix_pulse=dict(width=16, signal_scale_multiplier=1, epsilon=.0048))
        device = torch.device(device)
        arms = [Learner(model, seed, "D-counter-rms", rate, device, matrix_dynamics=mode, **opts)
                for mode in (None, "continuous", "quantized-forward")]
        x = torch.arange(16).reshape(2, 8)
        y = (x + 1) % 32
        for arm in arms[1:]:
            torch.testing.assert_close(arms[0].logits(x.to(device)), arm.logits(x.to(device)), rtol=0, atol=0)
        for arm in arms:
            loss, _ = arm.step(x, y, 16, 1, rate)
            self.assertIsNotNone(loss)
        for arm in arms[1:]:
            for name in arm.codes.q:
                self.assertTrue(torch.equal(arms[0].codes.q[name], arm.codes.q[name]))
                self.assertTrue(torch.equal(arms[0].codes.counters[name], arm.codes.counters[name]))
            self.assertTrue(torch.equal(arms[0].codes.rng.get_state(), arm.codes.rng.get_state()))
            replay = Learner(model, seed, "D-counter-rms", rate, device, matrix_dynamics=arm.matrix_dynamics, **opts)
            replay.restore(deepcopy(arm.state()))
            original, _ = arm.step(x, y, 16, 1, rate, True)
            restored, _ = replay.step(x, y, 16, 1, rate, True)
            self.assertEqual(original, restored)
            for name in arm.matrix_master:
                self.assertTrue(torch.equal(arm.matrix_master[name], replay.matrix_master[name]))

    def test_cpu(self):
        self.check_arms("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_arms("cuda")

    def test_update_clamp_and_ste(self):
        model = dict(layers=0, width=16, ff_width=32, heads=2, context=8, vocab=16)
        obj = Learner(model, 1, "D-counter-rms", .05, torch.device("cpu"), finer_matrix_grid=True,
                      minimum_code_rms=.0003, matrix_pulse=dict(width=16, signal_scale_multiplier=1, epsilon=.0048),
                      matrix_dynamics="quantized-forward")
        name = "output.weight"
        weight = obj.matrix_master[name]
        scale = obj.scales[name]
        weight.zero_()
        obj.matrix_probe_step(name, torch.ones_like(weight), .05, True)
        torch.testing.assert_close(weight, torch.full_like(weight, -.05 * scale * 4))
        obj.matrix_probe_step(name, torch.ones_like(weight), 100., True)
        weight.fill_(112 * scale)
        stat = obj.matrix_probe_step(name, -torch.ones_like(weight), .05, True)
        self.assertEqual(stat["boundary_clip_fraction"], 1)
        weights = obj.discrete_weights(gradients=True)
        obj.logits(torch.arange(8).reshape(1, -1), weights).sum().backward()
        self.assertGreater(weights[name].grad.abs().sum().item(), 0)
