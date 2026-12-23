import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.matched_moves import matched_pool


class MatchedMovesTests(unittest.TestCase):
    def test_shared_support_real_norms_and_sign_directions(self):
        n = 2048
        base = np.full(n, 8, dtype=np.int8)
        scales = np.full(n, .0625)
        results = [matched_pool(base, scales, 128, 2.8, 32, kind, np.random.default_rng(1))
                   for kind in ("iid", "orthogonal")]
        for (first, _, _), (second, _, _) in zip(results[0][0], results[1][0], strict=True):
            np.testing.assert_array_equal(first, second)
        for moves, _ in results:
            for axes, codes, norm in moves:
                self.assertEqual(np.count_nonzero(codes - base[axes]), 128)
                self.assertAlmostEqual(norm, np.linalg.norm((codes - base[axes]) * scales[axes]))
                self.assertLess(abs(norm - 2.8), .025)
        self.assertLess(np.mean([b["mean_abs_cosine"] for b in results[1][1]]),
                        np.mean([b["mean_abs_cosine"] for b in results[0][1]]))

    def test_saturated_coordinates_are_nonzero_and_never_wrap(self):
        base = np.tile(np.array([0, 15], dtype=np.int8), 1024)
        moves, _ = matched_pool(base, np.full(len(base), .0625), 128, 2.8, 16, "orthogonal", np.random.default_rng(77))
        for axes, codes, _ in moves:
            self.assertTrue(((codes >= 0) & (codes <= 15)).all())
            self.assertTrue((codes != base[axes]).all())

    def test_disjoint_support_is_orthogonal_in_real_coordinates(self):
        scale = np.tile([.016, .032, .59, .023], 1024)
        base = np.arange(len(scale), dtype=np.int16) % 16
        moves, blocks = matched_pool(base, scale, 128, 3.3, 16, "disjoint", np.random.default_rng(4))
        for offset in (0, 8):
            supports = [a for a, _, _ in moves[offset:offset+8]]
            self.assertEqual(len(set(np.concatenate(supports))), 8*128)
        self.assertEqual([b["max_abs_cosine"] for b in blocks], [0., 0.])
