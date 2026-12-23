import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from landscape.range_field import RangeField


class RangeFieldTests(unittest.TestCase):
    def test_compact_support_and_fixed_nonreset_bands(self):
        field=RangeField(np.eye(2),[[.5,.5]],[.8,.4,.2],compact=True)
        self.assertEqual(float(field.features(np.array([-1.,-1.])).sum()),0.)
        start=field.state_bytes()
        q=np.array([7,7],dtype=np.int8)
        a=np.array([0,1])
        field.update(q,a,np.array([12,12],dtype=np.int8),1.,band=0)
        old=field.weights.copy()
        field.update(q,a,np.array([11,12],dtype=np.int8),-.5,band=2)
        np.testing.assert_array_equal(field.weights[0],old[0])
        self.assertNotEqual(old[2,0],field.weights[2,0])
        self.assertEqual(field.state_bytes(),start)
