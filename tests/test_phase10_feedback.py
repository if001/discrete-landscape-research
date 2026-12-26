import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.E533.run import config, engine
from experiments.E536.run import METHODS


class FeedbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = config()
        cls.batch = torch.arange(14).reshape(2, 7)

    def test_matrix_matches_decoder_and_causal_prefix(self):
        model = engine("C-matrix", self.cfg, 12, 0.2, METHODS)
        tokens = self.batch[:, :-1]
        logits = model.forward_inputs(tokens)[0]
        torch.testing.assert_close(logits, model.logits(tokens), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(logits[:, :3], model.forward_inputs(tokens[:, :3])[0],
                                   atol=2e-6, rtol=2e-5)

    def test_local_signals_cover_model_without_retaining_graph(self):
        for method in ("C-block", "C-matrix", "C-shuffle"):
            with self.subTest(method=method):
                model = engine(method, self.cfg, 12, 0.2, METHODS)
                gradients = model.signal(self.batch)[0]
                self.assertEqual(gradients.keys(), model.codes.q.keys())
                self.assertTrue(all(not gradient.requires_grad for gradient in gradients.values()))
                self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients.values()))


if __name__ == "__main__":
    unittest.main()
