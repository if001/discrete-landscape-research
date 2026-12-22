import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.field_observations import MultiScaleField
from landscape.joint_surface import JointSurface, Observation


class MultiScaleTests(unittest.TestCase):
    def test_fixed_group_ratios_preserve_linear_updates(self):
        single = JointSurface(4)
        groups = [JointSurface(4), JointSurface(4)]
        weights = np.asarray([.25, .75])
        base = np.array([3, 5, 7, 9], np.int8)
        for axis, labels in enumerate(([.2, .3], [-.2, .3], [.1, -.1], [-.4, .6])):
            axes = np.array([axis])
            codes = np.array([base[axis] + 1], np.int8)
            single.update(Observation(base, axes, codes, weights @ labels))
            for group, delta in zip(groups, labels, strict=True):
                group.update(Observation(base, axes, codes, delta))
        axes = np.arange(4)
        codes = base + 1
        self.assertAlmostEqual(single.predict_delta(base, axes, codes),
                               weights @ [g.predict_delta(base, axes, codes) for g in groups], places=7)

    def test_concurrent_components_share_one_correction(self):
        field = MultiScaleField(4, (.4, 1.2), 64 * 1024, rate=.35, damping_ratio=.05)
        field.activate([0])
        obs = Observation(np.array([5, 6, 7, 8], np.int8), np.array([0, 2]), np.array([8, 9], np.int8), -.2)
        delta = (obs.base, obs.axes, obs.codes)
        first = field.predict_delta(*delta)
        field.add(1)
        self.assertEqual(first, field.predict_delta(*delta))
        residual, corrections = field.update(obs)
        self.assertAlmostEqual(sum(corrections), residual * .35 / 1.05, places=6)
        clone = MultiScaleField(4, (.4, 1.2), 64 * 1024, rate=.35, damping_ratio=.05)
        clone.load_state_dict(field.state_dict())
        self.assertEqual(clone.predict_delta(*delta), field.predict_delta(*delta))
        self.assertLessEqual(clone.bytes(), 64 * 1024)
