import unittest
from copy import deepcopy

import torch

from lowbit_learning.lm.learning import Learner
from lowbit_learning.signal_state import MatrixSignal, block_decode, block_encode


class SignalTests(unittest.TestCase):
    def test_zero_and_partial_blocks(self):
        values = torch.tensor([0., 0., 0., 0., 2., 1.])
        for signed in (False, True):
            codes, scales = block_encode(-values if signed else values, 4, signed)
            self.assertEqual(codes.dtype, torch.int8 if signed else torch.uint8)
            self.assertEqual(codes.shape, (2, 4))
            self.assertEqual(scales[0].item(), 0)
            self.assertEqual(codes[-1, 2:].tolist(), [0, 0])
            peak = 127 if signed else 255
            torch.testing.assert_close(block_decode(codes, scales, 6), -values if signed else values,
                                       atol=1 / peak + 1e-6, rtol=0)

    def test_gain_initialization_and_direction(self):
        h = torch.tensor([[1., 1.], [4., 4.]])
        a = MatrixSignal({"mode": "A"})
        b = MatrixSignal({"mode": "B", "beta": .99})
        c = MatrixSignal({"mode": "C", "beta": .99, "block_width": 4})
        d = MatrixSignal({"mode": "D", "beta": .9, "block_width": 4})
        adjusted, _ = a.transform("m", h.clone())
        torch.testing.assert_close(adjusted, torch.full_like(h, (8.5)**.5))
        torch.testing.assert_close(adjusted, b.transform("m", h.clone())[0])
        b.transform("m", torch.flip(h, [0]))
        torch.testing.assert_close(b.history["m"][0], torch.tensor([1.15, 15.85]))
        torch.testing.assert_close(c.transform("m", h.clone())[0], adjusted, rtol=.03, atol=.03)
        d.transform("m", h.clone())
        direction, _ = d.transform("m", -h * .5)
        self.assertTrue(bool((direction > 0).all()))
        for transform in (a, b, c, d):
            result, _ = transform.transform("zero", torch.zeros_like(h), True)
            self.assertFalse(bool(result.any()))

    def check_replay(self, device):
        torch.set_num_threads(2)
        spec = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
        common = dict(specification=spec, seed=5480, method="D-counter-rms", rate=.05,
                      device=torch.device(device), minimum_code_rms=.0003, finer_matrix_grid=True,
                      matrix_pulse={"width": 16, "signal_scale_multiplier": 1, "epsilon": .0048})
        tokens = torch.arange(16).reshape(2, 8)
        labels = tokens.roll(-1, dims=1)
        for mode in ("A", "B", "C", "D"):
            signal = {"mode": mode, "beta": .9, "block_width": 256}
            model = Learner(**common, matrix_signal=signal)
            full = Learner(**common, matrix_signal=signal)
            p15 = Learner(**common)
            model.step(tokens, labels, 16, 1, .05, True)
            full.step(tokens, labels, 16, 2, .05, True)
            p15.step(tokens, labels, 16, 1, .05)
            for name, q in model.codes.q.items():
                self.assertTrue(torch.equal(q, full.codes.q[name]))
                if q.ndim != 2:
                    self.assertTrue(torch.equal(q, p15.codes.q[name]))
                    self.assertTrue(torch.equal(model.codes.counters[name], p15.codes.counters[name]))
            for name, pair in model.signal_transform.history.items():
                for left, right in zip(pair, full.signal_transform.history[name], strict=True):
                    torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)
            pre = deepcopy(model.signal_transform.history)
            model.switch_matrix_pulse(4)
            for name, values in pre.items():
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(values, model.signal_transform.history[name], strict=True)))
            replay = Learner(**(common | {"matrix_pulse": common["matrix_pulse"] | {"width": 4}}), matrix_signal=signal)
            replay.restore(deepcopy(model.state()))
            for learner in (model, replay):
                learner.step(tokens, labels, 16, 1, .2)
            for name in model.codes.q:
                self.assertTrue(torch.equal(model.codes.q[name], replay.codes.q[name]))
                self.assertTrue(torch.equal(model.codes.counters[name], replay.codes.counters[name]))
            for name, row in model.signal_transform.history.items():
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(row, replay.signal_transform.history[name], strict=True)))
                if mode in ("C", "D"):
                    self.assertEqual(row[0].dtype, torch.uint8 if mode == "C" else torch.int8)
                    self.assertEqual(row[1].dtype, torch.float32)

    def test_cpu_replay(self):
        self.check_replay("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_replay(self):
        self.check_replay("cuda")
