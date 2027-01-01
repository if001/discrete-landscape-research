import unittest
from copy import deepcopy

import torch

from experiments.E569.run import equal_tree
from lowbit_learning.lm.memory_profile import ProfiledLearner


class FinalGradientTest(unittest.TestCase):
    def check(self, device):
        torch.set_num_threads(2)
        config = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
        kwargs = dict(minimum_code_rms=.0003, counter_diagnostics=True, finer_matrix_grid=True,
                      matrix_pulse={"width": 16, "signal_scale_multiplier": 1, "epsilon": .0048})
        opts = config, 5480, "D-counter-rms", .2, torch.device(device)
        ordinary = ProfiledLearner(*opts, profiling_mode="paired", samples=[], **kwargs)
        streamed = ProfiledLearner(*opts, profiling_mode="stream", samples=[], **kwargs)
        x = torch.arange(32).reshape(4, 8)
        labels = x.roll(-1, 1)
        for step in range(10):
            if step == 5:
                resumed = ProfiledLearner(*opts, profiling_mode="stream", samples=[], **kwargs)
                resumed.restore(deepcopy(streamed.state()))
                streamed = resumed
            left, _ = ordinary.step(x, labels, 32, 2, .2, step == 9)
            right, _ = streamed.step(x, labels, 32, 2, .2, step == 9)
            self.assertEqual(left, right)
        self.assertTrue(equal_tree(ordinary.state(), streamed.state()))

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check("cuda")
