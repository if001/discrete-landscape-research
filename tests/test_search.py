import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landscape.search import budgeted_oracle, episode, neighbors_table
from landscape.transitions import transition_episode, transition_masks


class SearchTest(unittest.TestCase):
    def test_only_previous_losses_are_visible_and_every_query_counts(self):
        truth = np.array([3., 2., 4., 0.])
        oracle = budgeted_oracle(truth, 3)
        seen = []
        def choose(points, values, unseen, rng):
            self.assertEqual(points.tolist(), [2] + seen)
            np.testing.assert_array_equal(values, truth[points])
            move = int(unseen[-1])
            seen.append(move)
            return move
        points, losses, _ = episode(4, [2], 3, oracle, choose, np.random.default_rng(0))
        self.assertEqual(points.tolist(), [2, 3, 1])
        np.testing.assert_array_equal(losses, [4, 0, 2])
        with self.assertRaises(ValueError):
            oracle(0)

    def test_nonperiodic_neighbors_and_duplicate_rejection(self):
        self.assertEqual(set(neighbors_table((4, 4))[0]), {1, 4})
        oracle = budgeted_oracle(np.arange(4), 3)
        oracle(0)
        with self.assertRaises(ValueError):
            oracle(0)

    def test_groups_and_evaluated_restarts(self):
        masks = transition_masks((2, 2))
        self.assertEqual(np.flatnonzero(masks["local"][0]).tolist(), [1, 2])
        self.assertEqual(np.flatnonzero(masks["paired_jump"][0]).tolist(), [3])
        truth = np.array([0., 2., 1., 3.])
        result = transition_episode([0], 4, budgeted_oracle(truth, 4),
                                    lambda points, losses: np.arange(4), masks["local"],
                                    np.random.default_rng(1))
        self.assertEqual(result["point"].tolist(), [0, 1, 2, 3])
        self.assertEqual(result["state_point"].tolist(), [0, 0, 0, 3])
        self.assertEqual(result["restart"].tolist(), [False, False, False, True])
        self.assertFalse(result["uphill"].any())


if __name__ == "__main__":
    unittest.main()
