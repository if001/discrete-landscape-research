"""Apply finite-state rules to matrices while preserving the chosen vector handling."""

import math

import torch

from ..accounting import memory
from ..discrete_rules import finite_transition, pack_history, unpack_history
from ..strength import rms_displacement
from .phase19 import MatchedDiscreteLearner


class FiniteStateLearner(MatchedDiscreteLearner):
    def __init__(self, *args, rule, **kwargs):
        super().__init__(*args, **kwargs)
        self.rule = rule
        self.matrix_audit = {}

    def matrix_update(self, name, weight, rate, diagnostic):
        scale = self.scales[name] * self.matrix_pulse["signal_scale_multiplier"]
        change, rms = rms_displacement(weight.grad, scale, rate, self.matrix_pulse["epsilon"])
        change.clamp_(-1., 1.)
        code = self.codes.q[name]
        if name not in self.codes.counters:
            self.codes.counters[name] = torch.full_like(code, 13 if self.rule == "history" else 0)
        state = self.codes.counters[name]
        evidence = ((torch.rand(code.shape, generator=self.rounding_generator(name), device=code.device)
                     < change.abs()) * change.sign()).to(torch.int8)
        width = self.matrix_pulse["width"]
        after, observed = finite_transition(code, state, evidence, width, self.tensor_bounds[name],
                                           self.rule, diagnostic=diagnostic)
        stride = max(1, math.ceil(code.numel() / 128))
        delta = (after.to(torch.int16) - code)
        sample = delta.flatten()[::stride]
        sample_direction = sample.sign().to(torch.int8)
        if name not in self.matrix_audit:
            self.matrix_audit[name] = {
                "age": torch.zeros_like(sample_direction, dtype=torch.int32),
                "last": torch.zeros_like(sample_direction),
                "totals": torch.zeros(5, device=code.device, dtype=torch.int64)}
        audit = self.matrix_audit[name]
        active = sample != 0
        audit["age"].add_(1)
        audit["totals"].add_(torch.stack(
            (delta.abs().sum(), delta.to(torch.int32).square().sum(), active.count_nonzero(),
             (audit["age"] * active).sum(), ((audit["last"] == -sample_direction) & active).count_nonzero())))
        audit["age"].masked_fill_(active, 0)
        audit["last"].copy_(torch.where(active, sample_direction, audit["last"]))
        self.codes.q[name] = after
        weight.grad = None
        if not diagnostic:
            return {}
        counter, history = unpack_history(state) if self.rule == "history" else (state, None)
        metrics = (rms, delta.count_nonzero(), *observed.values(), *audit["totals"])
        keys = ("code_gradient_rms", "moved_count", *observed,
                "cumulative_code_distance", "cumulative_squared_code_distance",
                "sample_completed_waits", "sample_completed_wait_steps", "sample_reverse_count")
        row = dict(zip(keys, torch.stack([v.double() for v in metrics]).cpu().tolist(), strict=True))
        row["counter_histogram"] = self.histogram(counter, -4, 4)
        if history is not None:
            row["history_histogram"] = self.histogram(history, -1, 1)
        return row

    @staticmethod
    def histogram(values, low, high):
        if torch.are_deterministic_algorithms_enabled():
            counts = torch.stack([(values == item).count_nonzero() for item in range(low, high + 1)])
        else:
            counts = values.float().histc(bins=high-low+1, min=low, max=high)
        return counts.cpu().tolist()

    @torch.no_grad()
    def discrete_step(self, weights, rate, diagnostic=False):
        records = {}
        for name, weight in weights.items():
            if name in self.tensor_bounds:
                row = self.matrix_update(name, weight, rate, diagnostic)
                if diagnostic:
                    records[name] = row
        records.update(super().discrete_step(
            {name: w for name, w in weights.items() if name not in self.tensor_bounds}, rate, diagnostic))
        return records

    @torch.no_grad()
    def switch_matrix_pulse(self, new_width, *, reset=False):
        if not reset:
            raise ValueError("Finite-state counters must reset at width change")
        if self.rule == "direction":
            return super().switch_matrix_pulse(new_width, reset=True)
        measured = {}
        for name in self.tensor_bounds:
            state = self.codes.counters[name]
            counter, history = unpack_history(state)
            measured[name] = {"evidence_discard_count": int(counter.count_nonzero()),
                              "history_retained_count": int(history.count_nonzero())}
            state.copy_(pack_history(torch.zeros_like(counter), history))
        self.matrix_pulse = self.matrix_pulse | {"width": new_width}
        return measured

    def state(self):
        state = super().state()
        state.update(phase19_finite_rule=self.rule, phase19_matrix_audit=self.matrix_audit)
        return state

    def restore(self, state):
        super().restore(state)
        if state["phase19_finite_rule"] != self.rule:
            raise ValueError("Finite rule differs from checkpoint")
        self.matrix_audit = {name: {key: value.to(self.device) for key, value in row.items()}
                             for name, row in state["phase19_matrix_audit"].items()}

    def capacity(self):
        result = super().capacity()
        previous_bits = 4
        matrix_bits = 3 if self.rule == "direction" else 5
        result["counter"]["logical_bits"] += (matrix_bits - previous_bits) * sum(
            v.numel() for name, v in self.codes.counters.items() if name in self.tensor_bounds)
        result.update(memory({"matrix_diagnostic_samples": self.matrix_audit}))
        return result
