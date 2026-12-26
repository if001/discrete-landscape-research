import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.E533.run import config, engine
from experiments.E535.run import METHODS
from lowbit_learning.target_learning import difference_target
from lowbit_learning.blocks import trace


class TargetTest(unittest.TestCase):
    def test_identity_target_on_two_layer_mlp(self):
        x = torch.randn(3, 4)
        first = torch.nn.Linear(4, 4)
        last = torch.nn.Linear(4, 4)
        h = first(x).tanh()
        z = last(h)
        target = (z + 0.1).detach()
        local = difference_target(h.detach(), z.detach(), target, None)
        torch.testing.assert_close(local - h.detach(), torch.full_like(h, 0.1))
        local_loss = (first(x).tanh() - local).square().mean()
        gradients = torch.autograd.grad(local_loss, tuple(last.parameters()), allow_unused=True)
        self.assertTrue(all(value is None for value in gradients))

    def test_transformer_targets_and_inverse_checkpoint(self):
        torch.set_num_threads(2)
        batch = torch.arange(14).reshape(2, 7)
        model = engine("B-lowrank", config(), 100, 0.2, METHODS)
        states, logits = trace(model.codes, batch[:, :-1])
        targets = model.targets(states, logits, batch[:, 1:])
        self.assertTrue(all(not value.requires_grad for value in targets))
        self.assertEqual([value.shape for value in targets], [value.shape for value in states])
        model.step(batch)
        restored = engine("B-lowrank", config(), 100, 0.2, METHODS)
        restored.load_state_dict(model.state_dict())
        self.assertEqual(model.step(batch), restored.step(batch))
        torch.testing.assert_close(model.logits(batch[:, :-1]), restored.logits(batch[:, :-1]))


if __name__ == "__main__":
    unittest.main()
