import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lowbit_learning.lm.data import BatchStream, batch_data
from lowbit_learning.lm.learning import Learner
from lowbit_learning.lm.model import Decoder


SMALL = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
ROWS = np.array([[2, 5, 6, 1, 4, 7, 1, 2, 3], [7, 3, 9, 6, 4, 1, 2, 5, 1]], dtype=np.uint16)


class Phase12LMTest(unittest.TestCase):
    def test_stream_resume_and_mask(self):
        stream = BatchStream(ROWS, 548)
        stream.take(3)
        resumed = BatchStream(ROWS, 548, stream.position)
        np.testing.assert_array_equal(stream.take(9), resumed.take(9))
        _, labels, count = batch_data(ROWS, 1)
        self.assertEqual(count, 13)
        self.assertEqual(labels[0, 3].item(), -100)
        self.assertEqual(labels[0, 2].item(), 1)

    def test_parameter_count(self):
        model = Decoder(layers=6, width=384, ff_width=1536, heads=6, context=512, vocab=8192)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 16_947_200)

    def test_context_diagnostic_preserves_absolute_positions(self):
        tokens = torch.arange(8).view(1, -1)
        spec = SMALL | {"layers": 0}
        for method in ("R0", "R1", "D-counter"):
            learner = Learner(spec, 548, method, .003, torch.device("cpu"))
            expected = learner.logits(tokens)[:, -3:]
            actual = learner.logits(tokens[:, -3:], position_offset=5)
            torch.testing.assert_close(actual, expected)

    def test_microbatch_token_weighting(self):
        x, y, valid = batch_data(ROWS, 1)
        full = Learner(SMALL, 548, "R0", .0003, torch.device("cpu"))
        micro = Learner(SMALL, 548, "R0", .0003, torch.device("cpu"))
        self.assertAlmostEqual(full.step(x, y, valid, 2, .0003)[0], micro.step(x, y, valid, 1, .0003)[0], places=6)
        for p, q in zip(full.model.parameters(), micro.model.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-6)

    def check_resume(self, device):
        x, y, valid = batch_data(ROWS, 1)
        for method in ("R0", "D-SR", "D-counter", "sign-group", "R1", "SGD", "QAT-SGD"):
            with self.subTest(method=method):
                model = Learner(SMALL, 548, method, .8, device)
                restored = Learner(SMALL, 548, method, .8, device)
                reference = Learner(SMALL, 548, "R0", .8, device)
                torch.testing.assert_close(model.logits(x.to(device)), reference.logits(x.to(device)))
                model.step(x, y, valid, 1, .8)
                with tempfile.TemporaryDirectory() as tmp:
                    checkpoint = Path(tmp) / "model.pt"
                    torch.save(model.state(), checkpoint)
                    restored.restore(torch.load(checkpoint, map_location="cpu", weights_only=True))
                model.step(x, y, valid, 1, .8)
                restored.step(x, y, valid, 1, .8)
                torch.testing.assert_close(model.logits(x.to(device)), restored.logits(x.to(device)), rtol=0, atol=0)
                if model.codes:
                    for a, b in zip(model.codes.q.values(), restored.codes.q.values(), strict=True):
                        self.assertTrue(torch.equal(a, b))
                        self.assertGreaterEqual(a.min().item(), -8)
                        self.assertLessEqual(a.max().item(), 7)
                    for a, b in zip(model.codes.counters.values(), restored.codes.counters.values(), strict=True):
                        self.assertTrue(torch.equal(a, b))
                        self.assertLess(a.abs().max().item(), 4)

    def test_sgd_decoupled_decay(self):
        learner = Learner(SMALL, 548, "SGD", .2, torch.device("cpu"))
        weights = dict(learner.model.named_parameters())
        p = weights["embedding.weight"]
        initial = p.detach().clone()
        p.grad = torch.full_like(p, 0.1)
        metrics = learner.sgd_decay({"embedding.weight": p}, .2, True)
        learner.optimizer.step()
        torch.testing.assert_close(p, initial * .998 - .02)
        self.assertAlmostEqual(metrics["embedding.weight"]["applied_decay_rms"],
                               float((initial * .998 - initial).square().mean().sqrt()))
        self.assertEqual(len(learner.optimizer.state), 0)

    def test_cpu_checkpoint_resume(self):
        self.check_resume(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_checkpoint_resume(self):
        self.check_resume(torch.device("cuda"))


if __name__ == "__main__":
    unittest.main()
