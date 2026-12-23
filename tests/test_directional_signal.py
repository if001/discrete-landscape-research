import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from landscape.baseline import Decoder
from landscape.directional_signal import linear_capture, signed_codes, signed_intervention


class DirectionSignalTests(unittest.TestCase):
    def test_hook_changes_output_and_restores_model(self):
        torch.set_num_threads(2)
        model=Decoder(2,16,2,32,4,16).eval()
        tokens=torch.tensor([[2,3,4,5,6],[1,2,1,3,4]])
        module=model.blocks[0].linear2
        ordinary=model(tokens[:,:-1])
        begin=linear_capture(model,tokens,module)
        change,slopes,cost=signed_intervention(model,tokens,module,begin,2,.05,np.random.default_rng(527))
        shifted=linear_capture(model,tokens,module,torch.as_tensor(change,dtype=ordinary.dtype))
        self.assertEqual(cost,4)
        self.assertEqual(len(slopes),2)
        self.assertFalse(torch.equal(shifted.logits,ordinary))
        torch.testing.assert_close(model(tokens[:,:-1]),ordinary,atol=0,rtol=0)

    def test_all_direction_controls_match_real_move_magnitude(self):
        base=np.arange(128,dtype=np.int16)%16
        direction=np.arange(128)-64
        for mode in ("random","direction","magnitude","shuffled"):
            axes, codes=signed_codes(base,direction,32,2,np.random.default_rng(1),mode=mode)
            self.assertEqual(len(axes),32)
            self.assertTrue(((codes>=0)&(codes<=15)).all())
            np.testing.assert_array_equal(np.abs(codes-base[axes]),np.full(32,2))
