import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from landscape.compact_field import CompactField


class CompactFieldTests(unittest.TestCase):
    def test_fixed_capacity_cumulative_and_resume(self):
        base=np.array([2,9],np.int8)
        point=np.array([6,10],np.int8)
        axes=np.arange(2)
        field=CompactField(np.array([0,1]),96,edges=[(0,1)],dynamic_slots=2,direction_width=2)
        capacity=field.state_bytes()
        field.update(base,axes,point,.7)
        self.assertNotEqual(field.predict_delta(base,axes,point),0.)
        old=field.predict_delta(base,axes,point)
        self.assertTrue(field.add_direction(base,axes,point))
        self.assertEqual(old,field.predict_delta(base,axes,point))
        for _ in range(40):
            field.update(base,axes,point,.7)
            self.assertEqual(capacity,field.state_bytes())
        clone=CompactField(np.array([0,1]),96,edges=[(0,1)],dynamic_slots=2,direction_width=2)
        clone.load_state_dict(field.state_dict())
        self.assertEqual(field.predict_delta(base,axes,point),clone.predict_delta(base,axes,point))
        field.update(base,axes,point,-.1)
        clone.update(base,axes,point,-.1)
        np.testing.assert_array_equal(field.coefficients,clone.coefficients)
        np.testing.assert_array_equal(base,np.array([2,9]))

    def test_explicit_cross_group_interaction(self):
        base=np.array([2,9],np.int8); axes=np.arange(2)
        first=np.array([5,9],np.int8); second=np.array([2,13],np.int8); both=np.array([5,13],np.int8)
        additive=CompactField([0,1],96,joint=False)
        joint=CompactField([0,1],96,edges=[(0,1)])
        for f in (additive,joint):
            f.update(base,axes,both,1.)
        def interaction(f):
            return f.predict_delta(base,axes,both)-f.predict_delta(base,axes,first)-f.predict_delta(base,axes,second)
        self.assertAlmostEqual(interaction(additive),0.,places=7)
        self.assertGreater(abs(interaction(joint)),1e-4)
