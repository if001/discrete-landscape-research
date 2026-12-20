import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.baseline import Decoder, DiscreteWeights
from landscape.learning import IntegerState, Quantized, datasets_for, discrete_step


class LearningTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(0)
        self.model = Decoder(1, 8, 2, 16, 4, 16)
        self.lattice = DiscreteWeights(self.model, -8, 7)
        self.tokens = torch.randint(16, (3, 5))

    def test_qat_and_integer_share_forward_and_only_qat_updates_master(self):
        left = IntegerState(copy.deepcopy(self.model), self.lattice.codes, self.lattice.scales, (-8, 7))
        right = IntegerState(copy.deepcopy(self.model), self.lattice.codes, self.lattice.scales, (-8, 7))
        qat = Quantized(right.model, self.lattice.scales, (-8, 7))
        qat.train()
        output = qat(self.tokens[:, :-1])
        torch.testing.assert_close(output, left.model(self.tokens[:, :-1]))
        output.square().mean().backward()
        for name, param in right.model.named_parameters():
            self.assertEqual(param.grad is not None, name in self.lattice.scales)
        locations = [left.location(0), left.location(3)]
        initial_codes = {name: value.clone() for name, value in left.codes.items()}
        result = discrete_step(left, self.tokens, "rbf", locations, np.random.default_rng(0),
                               {"candidates_per_step": 5, "rbf_length": 12, "rbf_ridge": 1e-6})
        self.assertEqual(result["forwards"], 5)
        self.assertEqual(len({tuple(row["codes"]) for row in result["candidates"]}), 5)
        self.assertLessEqual(result["loss"], result["baseline"])
        self.assertEqual(sum(int((initial_codes[k] != q).sum()) for k, q in left.codes.items()), result["changed"])
        self.assertTrue(all(p.grad is None for p in left.model.parameters()))

    def test_data_splits_and_markov_transition_support(self):
        reference = {"model": {"vocab": 16, "context": 4}, "data": {"train": 8, "validation": 4, "test": 4}}
        ordered = datasets_for("D1", {"data_seed": 50101}, reference)
        phases = [set(rows[:, 0].tolist()) for rows in ordered.values()]
        self.assertEqual(sum(map(len, phases)), len(set.union(*phases)))
        reference["model"]["context"] = 32
        noisy = datasets_for("D2", {"data_seed": 50101, "d2_rare_probability": 0.2}, reference)
        for rows in noisy.values():
            self.assertLessEqual(set(((rows[:, 1:] - rows[:, :-1]) % 16).flatten().tolist()), {1, 3})

    def test_local_oracle_and_audit_preserve_the_rbf_decision(self):
        outcomes = []
        for method, audit in (("rbf", False), ("rbf", True), ("oracle", False)):
            state = IntegerState(copy.deepcopy(self.model), self.lattice.codes, self.lattice.scales, (-8, 7))
            axes = [state.location(0), state.location(3)]
            outcome = discrete_step(state, self.tokens, method, axes, np.random.default_rng(0),
                                    {"candidates_per_step": 5, "rbf_length": 12, "rbf_ridge": 1e-6},
                                    audit=audit)
            outcomes.append((outcome, [state.code(axis) for axis in axes]))
        (rbf, rbf_codes), (audited, audited_codes), (oracle, _) = outcomes
        stats = audited.pop("oracle_audit")
        self.assertEqual((rbf, rbf_codes), (audited, audited_codes))
        self.assertEqual(stats["extra_forwards"], 4)
        self.assertEqual(oracle["forwards"], 9)
        self.assertEqual(len({tuple(c["codes"]) for c in oracle["candidates"]}), 9)
        self.assertEqual(stats["oracle_loss"], oracle["loss"])
        self.assertEqual(stats["chosen_loss_gap"], rbf["loss"] - oracle["loss"])

    def test_affine_codes_keep_normalization_center(self):
        name = next(name for name, p in self.model.named_parameters() if name.endswith("weight") and p.ndim == 1)
        center = {name: 1.0}
        scale = {name: 0.03125}
        rounding = Quantized(copy.deepcopy(self.model), scale, (-8, 7), center)
        integer = IntegerState(copy.deepcopy(self.model), rounding.codes(), scale, (-8, 7), center)
        torch.testing.assert_close(rounding(self.tokens[:, :-1]), integer.model(self.tokens[:, :-1]))
        integer.commit([(name, 0)], [-8])
        self.assertEqual(integer.params[name][0].item(), 0.75)


if __name__ == "__main__":
    unittest.main()
