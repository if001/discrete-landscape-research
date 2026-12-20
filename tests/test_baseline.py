import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.baseline import Decoder, DiscreteWeights, evaluate, loss_grid, periodic_data
from landscape.training import train_reference


class BaselineTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        self.model = Decoder(1, 8, 2, 16, 4, 8)
        self.data = periodic_data(4, 4, 8, 1)

    def test_loss_replay_and_causality(self):
        self.assertEqual(evaluate(self.model, self.data, 2), evaluate(self.model, self.data, 2))
        tokens = self.data[:, :-1].clone()
        changed = tokens.clone()
        changed[:, -1] = (changed[:, -1] + 1) % 8
        torch.testing.assert_close(self.model(tokens)[:, :-1], self.model(changed)[:, :-1])

    def test_discrete_grid_and_exception_restore(self):
        before = {name: p.detach().clone() for name, p in self.model.named_parameters()}
        discrete = DiscreteWeights(self.model, -1, 1)
        coords = [("output.weight", (0, 0)), ("output.weight", (0, 1))]
        losses = loss_grid(self.model, discrete, coords, [-1, 0, 1], self.data, 2)
        grid = np.array(losses).reshape(3, 3)
        np.testing.assert_allclose(np.fft.ifft2(np.fft.fft2(grid)).real, grid, atol=1e-12)
        mask = np.zeros(grid.shape, dtype=bool)
        mask[0, 0] = mask[2, 2] = True
        np.testing.assert_array_equal(grid[mask], [losses[0], losses[-1]])
        with self.assertRaises(IndexError):
            with discrete.applied([("output.weight", (99, 0), 0)]):
                pass
        for name, param in self.model.named_parameters():
            self.assertTrue(torch.equal(param, before[name]))

    def test_fixed_scales_are_reused_after_reference_training(self):
        before = DiscreteWeights(self.model, -8, 7)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = {"batch_size": 2, "steps": 2, "learning_rate": 0.001}
            data = {"train": self.data, "validation": self.data}
            milestones, validation, tokens = train_reference(self.model, config, data, directory, 0)
            self.assertEqual(milestones, [0, 1, 2])
            self.assertEqual(tokens, 16)
            saved = torch.load(directory / "checkpoints/step-2.pt", weights_only=True)
            self.model.load_state_dict(saved["model"])
            self.assertAlmostEqual(validation[2], evaluate(self.model, self.data, 2))
        fixed = DiscreteWeights(self.model, -8, 7, scales=before.scales)
        self.assertEqual(fixed.scales, before.scales)


if __name__ == "__main__":
    unittest.main()
