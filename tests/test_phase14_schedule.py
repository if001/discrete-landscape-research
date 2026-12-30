import unittest

from lowbit_learning.lm.scheduling import matching_schedule_checkpoint, strength_at


class ScheduleTest(unittest.TestCase):
    def test_rate_endpoints_and_middle(self):
        schedule = {"start_tokens": 8, "end_tokens": 16, "end_strength": .0125}
        self.assertEqual(strength_at(4, .05, schedule), .05)
        self.assertAlmostEqual(strength_at(12, .05, schedule), .03125)
        self.assertEqual(strength_at(20, .05, schedule), .0125)
        self.assertEqual(strength_at(20, .05, None), .05)

    def test_fork_requires_the_first_matching_schedule_boundary(self):
        baseline = {"seed": 5480, "rate": .05}
        rule = {"start_tokens": 8000000, "end_tokens": 16000000, "end_strength": .0125}
        request = baseline | {"strength_schedule": rule}
        checkpoint = {"tokens": 8003964, "curve": [{"tokens": 4002022}, {"tokens": 8003964}]}
        self.assertTrue(matching_schedule_checkpoint(baseline, request, checkpoint, 6144))
        self.assertFalse(matching_schedule_checkpoint(baseline | {"seed": 5481}, request, checkpoint, 6144))
        self.assertFalse(matching_schedule_checkpoint(baseline, request, checkpoint | {"tokens": 9004000}, 6144))


if __name__ == "__main__":
    unittest.main()
