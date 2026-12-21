import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from landscape.pair_surface import PairSurface


class PairSurfaceTest(unittest.TestCase):
    def test_centered_terms_have_no_marginal_and_restore_replay(self):
        model=PairSurface(4,12.,.35,.05,.25,centered=True)
        model.observe(np.array([1,3,5,7]),np.array([0,1]),np.array([15,10]),-.3)
        table=model.pairs[0]
        np.testing.assert_allclose(table.mean(axis=0),0.,atol=1e-7)
        np.testing.assert_allclose(table.mean(axis=1),0.,atol=1e-7)
        clone=PairSurface(4,12.,.35,.05,.25,centered=True)
        clone.load_state_dict(model.state_dict())
        for surface in (model,clone):
            surface.replay(np.random.default_rng(3),4)
        np.testing.assert_array_equal(model.pairs[0],clone.pairs[0])
        np.testing.assert_array_equal(model.values,clone.values)


if __name__=="__main__":
    unittest.main()
