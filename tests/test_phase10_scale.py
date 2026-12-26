import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.E533.run import engine
from experiments.E540.run import bounds, settings
from lowbit_learning.interfaces import initial_model
from lowbit_learning.state_transition import transition


class ScaleTest(unittest.TestCase):
    def test_precision_changes_preserve_endpoints_and_shape(self):
        for size, expected in (("base", 71200), ("wide", 155936)):
            base = settings(size, 4)
            architecture, scales, centers = initial_model(base, 3)
            self.assertEqual(sum(x.numel() for x in architecture.parameters()), expected)
            for bits in (2, 8):
                options = settings(size, bits)
                _, other_scales, other_centers = initial_model(options, 3)
                self.assertEqual(scales.keys(), other_scales.keys())
                for key, value in scales.items():
                    for reference_bound, new_bound in zip(bounds(4), bounds(bits), strict=True):
                        anchor = reference_bound * value + centers.get(key, 0.)
                        scaled = new_bound * other_scales[key] + other_centers[key]
                        self.assertAlmostEqual(anchor, scaled, places=12)

    def test_int8_boundary_does_not_wrap(self):
        code = torch.tensor([-128, 127], dtype=torch.int8)
        rng = torch.Generator().manual_seed(43)
        evidence = torch.tensor([-3, 3], dtype=torch.int8)
        torch.testing.assert_close(
            transition(code, torch.tensor([-1., 1.]), rng, (-128, 127), "counter", evidence), code)

    def test_wide_counter_all_precisions(self):
        torch.set_num_threads(2)
        batch = torch.arange(14).reshape(2, 7)
        for bits in (2, 4, 8):
            model = engine("D-counter", settings("wide", bits), 3, 3.2)
            model.step(batch)
            self.assertTrue(torch.isfinite(model.logits(batch[:, :-1])).all())
            self.assertEqual(model.memory()["codes"]["logical_bits"], bits * 155936)


if __name__ == "__main__":
    unittest.main()
