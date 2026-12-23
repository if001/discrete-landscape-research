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


class DecoderPrefixTests(unittest.TestCase):
    def test_earliest_change_controls_suffix(self):
        from torch.func import functional_call
        from landscape.partial_forward import DecoderPrefixCache

        model = Decoder(2, 8, 2, 16, 8, 8).eval()
        tokens = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]])
        cache = DecoderPrefixCache(model, tokens)
        cases = [
            (("output.bias",), "head"),
            (("norm.weight",), "norm"),
            (("blocks.1.linear2.weight",), "ffn-1"),
            (("blocks.0.linear1.weight", "output.weight"), "ffn-0"),
            (("blocks.0.self_attn.in_proj_weight", "blocks.1.linear2.bias"), "block-0"),
            (("embedding.weight", "blocks.1.norm2.bias"), "full"),
        ]
        for names, path in cases:
            with self.subTest(names=names), torch.no_grad():
                replacements = {name:model.get_parameter(name)+.01 for name in names}
                found, route = cache.logits(replacements)
                reference = functional_call(model, replacements, (tokens,))
                self.assertEqual(route, path)
                torch.testing.assert_close(found, reference, rtol=0, atol=1e-5)
        with torch.no_grad():
            model.norm.bias.add_(.1)
        with self.assertRaisesRegex(ValueError, "changed"):
            cache.logits({})
