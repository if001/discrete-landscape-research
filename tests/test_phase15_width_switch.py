import unittest

import torch

from lowbit_learning.state_transition import convert_counter_width, transition


class WidthSwitchTests(unittest.TestCase):
    def test_nonclipped_conversion_conserves_pending_displacement(self):
        q = torch.arange(-110, 92, dtype=torch.int8).repeat(7, 1)
        c = torch.arange(-3, 4, dtype=torch.int8).reshape(-1, 1).expand_as(q)
        original = 4 * q.int() + 16 * c.int()
        first, pending, lost, clamped = convert_counter_width(q, c, (-128, 112), 16, 4)
        self.assertTrue(torch.equal(4 * first.int() + 4 * pending.int(), original))
        self.assertFalse(bool(lost.any() or clamped.any()))
        rng = torch.Generator().manual_seed(15)
        # Accumulate new-width evidence between the two switches.
        second = transition(first, torch.full_like(first, .75, dtype=torch.float32), rng,
                            (-128, 112), "counter", pending, width=4)
        before_final = 4 * second.int() + 4 * pending.int()
        final, remainder, lost, clamped = convert_counter_width(second, pending, (-128, 112), 4, 1)
        self.assertTrue(torch.equal(4 * final.int() + remainder.int(), before_final))
        self.assertFalse(bool(lost.any() or clamped.any()))
        self.assertLessEqual(int(remainder.abs().max()), 3)

    def test_partial_clamp_counts_only_lost_evidence(self):
        q = torch.tensor([-125, 110, 112, -128], dtype=torch.int8)
        c = torch.tensor([-3, 3, 1, 1], dtype=torch.int8)
        after, pending, lost, clamped = convert_counter_width(q, c, (-128, 112), 16, 4)
        self.assertEqual(after.tolist(), [-128, 112, 112, -124])
        self.assertEqual(pending.tolist(), [0, 0, 0, 0])
        self.assertEqual(lost.tolist(), [-36, 40, 16, 0])
        self.assertEqual(clamped.tolist(), [True, True, True, False])
        self.assertTrue(torch.equal(4 * q.int() + 16 * c.int(),
                                    4 * after.int() + 4 * pending.int() + lost))

    def test_runner_split_and_post_switch_resume_match_uninterrupted(self):
        import json
        import tempfile
        from copy import deepcopy
        from pathlib import Path

        import numpy as np

        from lowbit_learning.lm.runner import execute

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "data"
            dataset.mkdir()
            spec = {"layers": 1, "width": 16, "ff_width": 32, "heads": 2, "context": 8, "vocab": 32}
            train = {"batch_sequences": 2, "microbatch_sequences": 1, "allow_tf32": False,
                     "warmup_updates": 2, "validation_tokens": [64, 128, 192], "pilot_validation_tokens": [],
                     "checkpoint_interval_tokens": 32, "diagnostic_updates": [1, 2],
                     "minimum_code_rms": .0003, "counter_diagnostics": True, "finer_matrix_grid": True,
                     "matrix_pulse": {"width": 16, "signal_scale_multiplier": 1, "epsilon": .0048}}
            config = {"model": spec, "train": train, "budget": {"main_tokens": 192}}
            manifest = {"vocab": 32, "context": 8, "eos": 1,
                        "splits": {"train": {"sequences": 4}, "validation": {"sequences": 4}}}
            (dataset / "manifest.json").write_text(json.dumps(manifest))
            rows = (np.arange(36).reshape(4, 9) % 30 + 2).astype("<u2")
            for split in manifest["splits"]:
                rows.tofile(dataset / (split + ".bin"))
            switch = {"start_tokens": 64, "new_width": 4, "new_strength": .2}

            def train_run(settings, resume=None):
                return execute(settings, "E563", dataset, root / "runs", "D-counter-rms",
                               5480, .05, "main", "cpu", resume)

            prefix = deepcopy(config)
            prefix["budget"]["main_tokens"] = 64
            fork = train_run(prefix) / "checkpoint-0000004.pt"
            train["matrix_width_switch"] = switch
            continuous = train_run(config)
            branched = train_run(config, fork)
            resumed = train_run(config, branched / "checkpoint-0000004-post-width-switch.pt")
            for other in (branched, resumed):
                expected = torch.load(continuous / "checkpoint-0000012.pt", weights_only=True)
                actual = torch.load(other / "checkpoint-0000012.pt", weights_only=True)
                self.assertEqual(expected["curve"], actual["curve"])
                self.assertEqual(expected["position"], actual["position"])
                self.assertEqual(expected["matrix_switch_record"], actual["matrix_switch_record"])
                self.assertEqual(actual["learner"]["matrix_pulse"]["width"], 4)
                for key in ("codes", "counters"):
                    for name in expected["learner"][key]:
                        self.assertTrue(torch.equal(expected["learner"][key][name], actual["learner"][key][name]))
                self.assertTrue(torch.equal(expected["learner"]["rounding_rng"], actual["learner"]["rounding_rng"]))

    def test_reset_preserves_weights_and_discards_only_matrix_counters(self):
        from lowbit_learning.lm.learning import Learner

        spec = {"layers": 1, "width": 16, "ff_width": 32, "heads": 2, "context": 8, "vocab": 32}
        for width in (16, 4):
            with self.subTest(width=width):
                learner = Learner(spec, 5480, "D-counter-rms", .05, torch.device("cpu"),
                                  minimum_code_rms=.0003, finer_matrix_grid=True,
                                  matrix_pulse={"width": 16, "signal_scale_multiplier": 1, "epsilon": .0048})
                learner.codes.counters = {name: torch.ones_like(q) for name, q in learner.codes.q.items()}
                initial = {name: q.clone() for name, q in learner.codes.q.items()}
                result = learner.switch_matrix_pulse(width, reset=True)
                self.assertEqual(learner.matrix_pulse["width"], width)
                for name, code in learner.codes.q.items():
                    self.assertTrue(torch.equal(code, initial[name]))
                    if name in learner.tensor_bounds:
                        self.assertFalse(bool(learner.codes.counters[name].any()))
                        self.assertEqual(result[name]["lost_evidence_in_new_units"], code.numel() * 16 // width)
                        self.assertEqual(result[name]["real_l1"], 0)
                    else:
                        self.assertTrue(bool(learner.codes.counters[name].all()))
