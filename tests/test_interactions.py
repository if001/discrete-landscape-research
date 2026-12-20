import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.interactions import contrast_basis, rank1_pairs


class ContrastTest(unittest.TestCase):
    def test_four_axis_basis_is_orthonormal_and_stratified(self):
        basis, axes = contrast_basis(4)
        self.assertEqual(basis.shape, (81, 80))
        np.testing.assert_allclose(basis.T @ basis, np.eye(80), atol=1e-12)
        self.assertEqual([sum(len(term) == degree for term in axes) for degree in range(1, 5)], [8, 24, 32, 16])

    def test_rank_one_projection_preserves_single_contrast(self):
        basis, axes = contrast_basis(2)
        target = 2.0 + basis[:, -1]
        observed = np.arange(9)
        estimated = rank1_pairs(basis, axes, observed, target, 1e-10)
        np.testing.assert_allclose(target, estimated, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
