import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from landscape.mixture_field import MixtureField, logsumexp


class MixtureTests(unittest.TestCase):
    def test_stable_density_normalization_and_restart(self):
        rng=np.random.default_rng(528)
        p=np.eye(3)
        mix=MixtureField(p,4,rng,heterogenous=True,correlated=True)
        old=np.array([0,7,15],dtype=np.int8)
        new=np.array([5,4,9],dtype=np.int8)
        axes=np.arange(3)
        before=mix.state_bytes()
        self.assertAlmostEqual(logsumexp(mix.logits-logsumexp(mix.logits)),0.)
        for _ in range(20):
            error=mix.update(old,axes,new,.05,move_shape=True)
            self.assertTrue(np.isfinite(error))
        self.assertEqual(mix.state_bytes(),before)
        clone=MixtureField(p,4,rng,heterogenous=True,correlated=True)
        clone.load_state_dict(mix.state_dict())
        self.assertAlmostEqual(clone.energy(new)-clone.energy(old),mix.predict_delta(old,axes,new))
        self.assertEqual(clone.update(old,axes,new,.01),mix.update(old,axes,new,.01))
