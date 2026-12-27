import io
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.E533.run import config, dataset_set, engine
from lowbit_learning.state_transition import transition


class BaselineTransitionTest(unittest.TestCase):
    def test_constant_reversal_and_boundary(self):
        code = torch.tensor([0, 1, -8, 7, 2], dtype=torch.int8)
        counter = torch.zeros_like(code)
        rng = torch.Generator().manual_seed(100)
        step = torch.tensor([9., 1., -1., 1., 0.])
        for _ in range(3):
            code = transition(code, step, rng, (-8, 7), "counter", counter)
        self.assertEqual(counter.tolist(), [3, 3, 0, 0, 0])
        code = transition(code, torch.tensor([1., -1., -1., 1., 0.]), rng, (-8, 7), "counter", counter)
        self.assertEqual(code.tolist(), [1, 1, -8, 7, 2])
        self.assertEqual(counter.tolist(), [0, 2, 0, 0, 0])
        for _ in range(2):
            code = transition(code, -step, rng, (-8, 7), "counter", counter)
        self.assertEqual(counter.tolist(), [-2, 0, 2, -2, 0])

    def test_probability_and_phase10_int4_arithmetic(self):
        rng = torch.Generator().manual_seed(541)
        reference = torch.Generator().manual_seed(541)
        q = torch.zeros(8192, dtype=torch.int8)
        c = torch.zeros_like(q)
        displacement = torch.tensor([0.025, -0.125, 0., 0.75]).repeat(2048)
        for index in range(24):
            direction = displacement if index < 9 else -displacement
            prior = c.clone()
            draw = torch.rand(q.shape, generator=reference) < direction.abs()
            evidence = direction.sign().to(torch.int8) * draw
            accumulated = (prior + evidence).clamp(-8, 7)
            pulse = accumulated.sign() * (accumulated.abs() >= 4)
            expected_c = accumulated - 4 * pulse
            expected_c[((q == -8) & (expected_c < 0)) | ((q == 7) & (expected_c > 0))] = 0
            expected_q = (q + pulse).clamp(-8, 7)
            q = transition(q, direction, rng, (-8, 7), "counter", c)
            torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
            torch.testing.assert_close(c, expected_c, rtol=0, atol=0)
            if index == 0:
                for offset, p in enumerate(displacement[:4].abs()):
                    self.assertLess(abs(float((evidence[offset::4] != 0).float().mean() - p)), 0.03)
        torch.testing.assert_close(rng.get_state(), reference.get_state())

    def test_serialized_resume_preserves_data_model_and_rng(self):
        torch.set_num_threads(2)
        cfg = config()
        seed = 0
        sets, _ = dataset_set("D4", cfg["learning"], cfg["ref"])
        training = sets["train"]
        model = engine("D-counter", cfg, seed, 3.2)
        rng = np.random.default_rng(seed + 52520)
        for _ in range(7):
            model.step(training[rng.choice(len(training), 8, replace=False)])
        buffer = io.BytesIO()
        torch.save({"model": model.state_dict(), "data_rng": rng.bit_generator.state}, buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, weights_only=True)
        resumed = engine("D-counter", cfg, seed, 3.2)
        resumed.load_state_dict(checkpoint["model"])
        other_rng = np.random.default_rng()
        other_rng.bit_generator.state = checkpoint["data_rng"]
        for _ in range(11):
            indices = rng.choice(len(training), 8, replace=False)
            np.testing.assert_array_equal(indices, other_rng.choice(len(training), 8, replace=False))
            self.assertEqual(model.step(training[indices]), resumed.step(training[indices]))
        for name in model.codes.q:
            torch.testing.assert_close(model.codes.q[name], resumed.codes.q[name], rtol=0, atol=0)
            torch.testing.assert_close(model.codes.counters[name], resumed.codes.counters[name], rtol=0, atol=0)
        torch.testing.assert_close(model.codes.rng.get_state(), resumed.codes.rng.get_state(), rtol=0, atol=0)
        tokens = sets["validation"][:8, :-1]
        torch.testing.assert_close(model.logits(tokens), resumed.logits(tokens), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
