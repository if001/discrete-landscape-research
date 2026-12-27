from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.E533.run import engine
from experiments.E542.run import settings
from lowbit_learning.counter_study import CounterStudy, clipped_immediate
from lowbit_learning.state_transition import transition


class AccumulationTest(unittest.TestCase):
    def test_t1_matches_immediate_including_boundaries(self):
        torch.set_num_threads(2)
        q = torch.arange(-8, 8, dtype=torch.int8).repeat(8)
        c = torch.zeros_like(q)
        rng = torch.Generator().manual_seed(42)
        other = torch.Generator().manual_seed(42)
        for displacement in torch.randn(16, q.numel(), generator=torch.Generator().manual_seed(21)):
            immediate = clipped_immediate(q, displacement, rng, (-8, 7))
            q = transition(q, displacement, other, (-8, 7), "counter", c, 1)
            torch.testing.assert_close(q, immediate, rtol=0, atol=0)
            self.assertEqual(int(c.count_nonzero()), 0)
        torch.testing.assert_close(rng.get_state(), other.get_state())

    def test_t4_matches_uninstrumented_reference(self):
        torch.set_num_threads(2)
        cfg = settings("E542")
        original = engine("D-counter", cfg, 3, 3.2)
        study = CounterStudy(cfg, 3, 3.2, "counter-T4")
        batch = torch.arange(14).reshape(2, 7)
        for _ in range(12):
            self.assertEqual(original.step(batch)["loss"], study.step(batch)["loss"])
        for name in original.codes.q:
            torch.testing.assert_close(original.codes.q[name], study.codes.q[name], rtol=0, atol=0)
            torch.testing.assert_close(original.codes.counters[name], study.codes.counters[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
