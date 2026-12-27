from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.E544.run import PackedStudy
from experiments.E542.run import settings
from lowbit_learning.counter_codec import pack_residual, residual_bits, unpack_residual


class CounterCodecTest(unittest.TestCase):
    def test_signed_ranges_and_partial_bytes(self):
        for threshold, width in ((1, 0), (2, 2), (4, 3), (7, 4)):
            self.assertEqual(residual_bits(threshold), width)
            values = torch.randint(1-threshold, threshold, (5, 7), dtype=torch.int8)
            packed = pack_residual(values, threshold)
            self.assertEqual(packed.numel(), (values.numel() * width + 7) // 8)
            torch.testing.assert_close(unpack_residual(packed, values.shape, threshold), values, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            pack_residual(torch.tensor([4], dtype=torch.int8), 4)

    def test_packed_model_keeps_the_same_continuation(self):
        torch.set_num_threads(2)
        cfg = settings("E543")
        batch = torch.arange(14).reshape(2, 7)
        first = PackedStudy(cfg, 3, 3.2, "grad-fp32")
        second = PackedStudy(cfg, 3, 3.2, "grad-fp32")
        for _ in range(6):
            first.step(batch)
        second.load_state_dict(first.state_dict())
        for _ in range(10):
            self.assertEqual(first.step(batch), second.step(batch))
        for key, counter in first.codes.counters.items():
            torch.testing.assert_close(counter, second.codes.counters[key], rtol=0, atol=0)
            torch.testing.assert_close(first.codes.q[key], second.codes.q[key], rtol=0, atol=0)
        torch.testing.assert_close(first.codes.rng.get_state(), second.codes.rng.get_state(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
