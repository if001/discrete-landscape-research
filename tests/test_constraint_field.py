import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from landscape.constraint_field import QuadraticConstraint


class ConstraintFieldTests(unittest.TestCase):
    def test_dense_matches_direct_multioutput_and_resumes(self):
        rng=np.random.default_rng(9)
        x=rng.normal(size=(30,4))
        y=rng.normal(size=(30,2))
        w=rng.uniform(-1,1,size=(7,2,4))
        fit=QuadraticConstraint(4,2)
        size=fit.state_bytes()
        fit.observe(x[:12],y[:12])
        resumed=QuadraticConstraint(4,2)
        resumed.load_state_dict(fit.state_dict())
        resumed.observe(x[12:],y[12:])
        direct=np.mean((np.einsum("ni,bki->bnk",x,w)-y)**2,axis=(1,2))
        np.testing.assert_allclose(resumed.energy(w),direct,atol=1e-12)
        self.assertEqual(resumed.state_bytes(),size)

    def test_projected_ridge_returns_update_in_subspace(self):
        x=np.eye(4)
        p=x[:,:2]
        field=QuadraticConstraint(4,projection=p)
        field.observe(x,np.array([2.,-1.,0.,0.]))
        move=field.direction(np.zeros((1,4)),1.)
        np.testing.assert_allclose(move,[[1.,-.5,0.,0.]])
        self.assertLess(field.energy(move)[0],field.energy(np.zeros((1,4)))[0])
