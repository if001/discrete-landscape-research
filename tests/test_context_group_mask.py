import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E519.groups import rule_mask
from landscape.context_data import generate


class RuleGroupTests(unittest.TestCase):
    def test_matches_saved_context_tags(self):
        for task in ("D3", "D4"):
            splits = generate(task, {"train":64,"validation":16,"test":16}, 32, 51353)
            for tokens, tags in splits.values():
                observed = rule_mask(torch.from_numpy(tokens), task)
                target = torch.from_numpy(tags[:, 1:, 0] > 0)
                self.assertTrue(torch.equal(observed, target), task)
