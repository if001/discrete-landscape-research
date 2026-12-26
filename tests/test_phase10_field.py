import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.E528.linear import linear_case
from lowbit_learning.field_learning import accumulate, closest_code


class FieldTest(unittest.TestCase):
    def test_e528_dense_sufficient_statistics(self):
        plan = json.loads((ROOT / "configs" / "experiments" / "E528.json").read_text())
        result = linear_case(534, 4, "correlated", plan)
        rows = {row["field"]: row for row in result["results"]}
        self.assertLess(rows["dense"]["max_error"], plan["exact_atol"])
        self.assertGreater(rows["diagonal"]["max_error"], rows["dense"]["max_error"])

    def test_diagonal_preserves_gradient_before_compression(self):
        x = torch.tensor([[1., 2.], [1., -1.], [2., 1.]])
        w = torch.tensor([[0., 1.]], requires_grad=True)
        target = (x @ w.detach().T) + torch.tensor([[0.5], [-0.25], [1.5]])
        a = x.square().mean(0)
        b = w.detach() * a + (target - x @ w.detach().T).T @ x / len(x)
        exact = (x @ w.T - target).square().mean()
        diagonal = (w.square() * a - 2 * w * b).sum()
        torch.testing.assert_close(torch.autograd.grad(exact, w)[0], torch.autograd.grad(diagonal, w)[0])
        state = accumulate(a, b, None, len(x))
        merged = accumulate(a, b, state, len(x))
        self.assertEqual(merged[0], 2 * len(x))
        self.assertEqual([value.shape for value in state[1:]], [value.shape for value in merged[1:]])
        actual = closest_code(torch.tensor([[0, 6]], dtype=torch.int8), torch.tensor([0., 1.]),
                              torch.tensor([[3., 8.]]), 1., 0., (-8, 7))
        self.assertEqual(actual.tolist(), [[0, 7]])


if __name__ == "__main__":
    unittest.main()
