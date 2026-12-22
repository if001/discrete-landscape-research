import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.baseline import Decoder, token_loss
from landscape.partial_forward import FinalProjectionCache


class PartialForwardTests(unittest.TestCase):
    def test_exact_head_change_and_cache_invalidation(self):
        model = Decoder(1, 8, 2, 16, 8, 8).eval()
        batch = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]])
        head = model.output
        cache = FinalProjectionCache(model, batch, head)
        rows, columns = torch.tensor([1, 1, 2]), torch.tensor([0, 3, 2])
        change = torch.tensor([.1, -.2, .3])
        observed = cache.loss(rows, columns, change)
        with torch.no_grad():
            head.weight[rows, columns] += change
            expected = float(token_loss(model, batch))
        self.assertAlmostEqual(observed, expected, places=6)
        with self.assertRaisesRegex(ValueError, "changed"):
            cache.loss(rows, columns, change)

    def test_weight_sharing_is_rejected(self):
        model = Decoder(1, 8, 2, 16, 8, 8).eval()
        model.output.weight = model.embedding.weight
        with self.assertRaisesRegex(ValueError, "untied"):
            FinalProjectionCache(model, torch.tensor([[0, 1, 2, 3]]), model.output)
