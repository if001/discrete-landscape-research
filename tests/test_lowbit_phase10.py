import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from lowbit_learning.accounting import memory
from lowbit_learning.state_transition import transition


class Phase10StateTests(unittest.TestCase):
    def test_rounding_matches_expectation_and_codes_stay_legal(self):
        seed=torch.Generator().manual_seed(1)
        code=torch.zeros(30000,dtype=torch.int8)
        draws=transition(code,torch.full(code.shape,.27),seed,(-8,7))
        self.assertAlmostEqual(draws.float().mean().item(),.27,delta=.01)
        self.assertTrue(torch.equal(transition(torch.tensor([7,-8],dtype=torch.int8),
                                              torch.tensor([10.,-10.]),seed,(-8,7)),torch.tensor([7,-8],dtype=torch.int8)))

    def test_counter_consumes_event_and_memory_deduplicates_views(self):
        seed=torch.Generator().manual_seed(1)
        code=torch.tensor([0,7],dtype=torch.int8)
        counter=torch.zeros_like(code)
        for _ in range(4):
            code=transition(code,torch.ones(2),seed,(-8,7),"counter",counter)
        self.assertEqual(code.tolist(),[1,7])
        self.assertEqual(counter.tolist(),[0,0])
        measured=memory({"codes":[code,code[:1]],"counter":counter},{"codes":4,"counter":4})
        self.assertEqual(measured["codes"],{"actual_bytes":2,"logical_bits":8})
