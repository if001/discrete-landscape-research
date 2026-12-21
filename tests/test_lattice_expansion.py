import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.lattice import affine_levels, nested_factor, promote_surface
from landscape.surface_models import AxisSurface


class ExpansionTest(unittest.TestCase):
    def test_real_values_stay_fixed_at_embedded_indices(self):
        scales = {"weight": 0.043}
        for a,b in ((4,16),(4,256),(16,256)):
            factor = nested_factor(a,b)
            old, old_scales, old_centers = affine_levels(scales,a,7.)
            new, new_scales, new_centers = affine_levels(scales,b,7.)
            first = (np.arange(a)+old[0])*old_scales["weight"]+old_centers["weight"]
            after = (np.arange(a)*factor+new[0])*new_scales["weight"]+new_centers["weight"]
            np.testing.assert_allclose(first,after,atol=1e-15)
        with self.assertRaises(ValueError):
            nested_factor(4,8)

    def test_transfer_preserves_old_predictions_and_measured_observations(self):
        model = AxisSurface(4,12.,.35,.05,coordinates=np.linspace(-7,7,4))
        model.width_codes = 12.
        origin = np.array([0,1,2,3])
        axes = np.array([0,1])
        move = np.array([1,3])
        model.observe(origin,axes,move,-.33)
        after = promote_surface(model,16,7.)
        np.testing.assert_array_equal(model.values,after.values[:,::5])
        self.assertAlmostEqual(after.predict_delta(origin*5,axes,move*5),model.predict_delta(origin,axes,move))
        self.assertEqual(len(after.history),1)
        self.assertEqual(after.history[0][-1],-.33)
        self.assertFalse(promote_surface(model,16,7.,discard=True).history)


if __name__=="__main__":
    unittest.main()
