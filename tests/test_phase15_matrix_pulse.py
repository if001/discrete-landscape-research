import os
import unittest
from copy import deepcopy

import torch
from torch.nn import functional as F

from lowbit_learning.lm.learning import Learner
from lowbit_learning.state_transition import transition


class MatrixPulseTests(unittest.TestCase):
    def test_width_one_preserves_legacy_codes_counters_and_rng(self):
        rng = torch.Generator().manual_seed(14)
        legacy_rng = torch.Generator().manual_seed(14)
        code = torch.arange(-128, 113, dtype=torch.int16).to(torch.int8)
        expected = code.clone()
        counter = torch.zeros_like(code)
        legacy_counter = counter.clone()
        for step in range(30):
            displacement = torch.linspace(-1.5, 1.5, code.numel()).roll(step * 13)
            code = transition(code, displacement, rng, (-128, 112), "counter", counter, width=1)
            clamped = displacement.clamp(-1, 1)
            draw = torch.rand(expected.shape, generator=legacy_rng) < clamped.abs()
            legacy_counter.add_((draw * clamped.sign()).to(torch.int8)).clamp_(-8, 7)
            pulse = (legacy_counter.abs() >= 4) * legacy_counter.sign()
            legacy_counter.sub_(4 * pulse)
            legacy_counter.masked_fill_(((expected == -128) & (legacy_counter < 0)) |
                                        ((expected == 112) & (legacy_counter > 0)), 0)
            expected = (expected.to(torch.int16) + pulse).clamp(-128, 112).to(torch.int8)
            self.assertTrue(torch.equal(code, expected))
            self.assertTrue(torch.equal(counter, legacy_counter))
        self.assertTrue(torch.equal(rng.get_state(), legacy_rng.get_state()))

    def test_wide_signed_pulses_clamp_without_overflow(self):
        code = torch.tensor([-126, -128, 111, 112, 13, -11, 7], dtype=torch.int8)
        counter = torch.tensor([-3, 0, 3, 0, 3, -3, 1], dtype=torch.int8)
        signal = torch.tensor([-1., -1., 1., 1., 1., -1., -1.])
        stats = {}
        result = transition(code, signal, torch.Generator().manual_seed(9), (-128, 112),
                            "counter", counter, width=16, observations=stats, measure_clamp=True)
        self.assertEqual(result.tolist(), [-128, -128, 112, 112, 29, -27, 7])
        self.assertEqual(counter.tolist(), [0] * 7)
        self.assertEqual(int(stats["pulse_clamp_count"]), 2)
        self.assertEqual(int(stats["boundary_discard_count"]), 2)
        self.assertEqual(int(stats["threshold_count"]), 4)
        self.assertEqual(int(stats["cancelled_count"]), 1)

    def check_equivalence(self, device):
        spec = dict(layers=1, width=32, ff_width=64, heads=4, context=12, vocab=45)
        common = dict(specification=spec, seed=5480, method="D-counter-rms", rate=.05,
                      device=torch.device(device), minimum_code_rms=.0003, counter_diagnostics=True)
        fine_options = dict(finer_matrix_grid=True,
                            matrix_pulse=dict(width=16, signal_scale_multiplier=16, epsilon=.0003))
        int4 = Learner(**common)
        int8 = Learner(**common, **fine_options)
        for name, q in int4.codes.q.items():
            factor = 16 if q.ndim == 2 else 1
            int8.codes.q[name] = (q.to(torch.int16) * factor).to(torch.int8)
        tokens = torch.arange(24, device=device).reshape(2, 12)
        labels = tokens.roll(-1, dims=1)
        moved = 0
        for update in range(8):
            if update == 4:
                resumed = Learner(**common, **fine_options)
                resumed.restore(deepcopy(int8.state()))
                int8 = resumed
            weights = [learner.codes.decode(gradients=True) for learner in (int4, int8)]
            logits = [learner.logits(tokens, params) for learner, params in zip((int4, int8), weights, strict=True)]
            torch.testing.assert_close(*logits, atol=0, rtol=0)
            for output in logits:
                F.cross_entropy(output.flatten(0, 1), labels.flatten()).backward()
            for name in weights[0]:
                torch.testing.assert_close(weights[0][name], weights[1][name], atol=0, rtol=0)
                torch.testing.assert_close(weights[0][name].grad, weights[1][name].grad, atol=0, rtol=0)
            old, fine = (learner.discrete_step(params, .05, diagnostic=True)
                         for learner, params in zip((int4, int8), weights, strict=True))
            for name, q in int4.codes.q.items():
                factor = 16 if q.ndim == 2 else 1
                self.assertTrue(torch.equal(q.to(torch.int16) * factor, int8.codes.q[name]))
                self.assertTrue(torch.equal(int4.codes.counters[name], int8.codes.counters[name]))
                for key in ("evidence_count", "cancelled_count", "threshold_count", "moved_count"):
                    self.assertEqual(old[name][key], fine[name][key])
                self.assertEqual(fine[name]["code_distance"], old[name]["moved_count"] * factor)
                self.assertEqual(fine[name]["residue_switch_count"], 0)
                if factor == 16:
                    moved += old[name]["moved_count"]
        self.assertGreater(moved, 0)
        self.assertTrue(torch.equal(int4.codes.rng.get_state(), int8.codes.rng.get_state()))

    def test_cpu_mapped_model_and_checkpoint_resume(self):
        torch.set_num_threads(2)
        self.check_equivalence("cpu")

    @unittest.skipUnless(torch.cuda.is_available() or os.environ.get("E562_REQUIRE_CUDA"), "CUDA unavailable")
    def test_cuda_mapped_model_and_checkpoint_resume(self):
        self.check_equivalence("cuda")
