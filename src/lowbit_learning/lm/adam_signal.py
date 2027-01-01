"""Use AdamW proposals as input to fixed-grid matrix transitions."""

import math

import torch

from ..accounting import memory
from ..state_transition import transition
from .learning import WEIGHT_DECAY
from .phase19 import MatchedDiscreteLearner

BETAS = .9, .999
EPSILON = 1e-8


@torch.no_grad()
def adamw_displacement(weight, gradient, moment, variance, lr, step):
    beta1, beta2 = BETAS
    moment.lerp_(gradient, 1 - beta1)
    variance.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
    denominator = variance.sqrt().div_(math.sqrt(1 - beta2**step)).add_(EPSILON)
    delta = moment.div(denominator).mul_(-lr / (1 - beta1**step))
    return delta.add_(weight, alpha=-lr * WEIGHT_DECAY)


class AdamSignalLearner(MatchedDiscreteLearner):
    def __init__(self, *args, transition_mode, **kwargs):
        super().__init__(*args, **kwargs)
        if transition_mode not in ("sr", "counter", "sr-clipped"):
            raise ValueError("Unknown AdamW matrix transition")
        self.transition_mode = transition_mode
        self.matrix_moments = {}
        self.interval = torch.zeros(3, device=self.device, dtype=torch.float64)
        self.local_samples = {}

    @torch.no_grad()
    def discrete_step(self, weights, rate, diagnostic=False):
        step = self.update_count + 1
        width = self.matrix_pulse["width"]
        threshold = self.matrix_pulse.get("threshold", 4)
        per_tensor = {}
        interval_point = bool(diagnostic)
        for name, weight in weights.items():
            if name not in self.tensor_bounds:
                continue
            if name not in self.matrix_moments:
                self.matrix_moments[name] = (torch.zeros_like(weight), torch.zeros_like(weight))
            moment, variance = self.matrix_moments[name]
            delta = adamw_displacement(weight, weight.grad, moment, variance, rate, step)
            scale = self.scales[name]
            limit = scale * width / threshold
            code = self.codes.q[name]
            bounds = self.tensor_bounds[name]
            limited = delta.clamp(-limit, limit)
            absolute = delta.abs()
            self.interval.add_(torch.stack((absolute.sum(dtype=torch.float64),
                                           (absolute - limited.abs()).sum(dtype=torch.float64),
                                           (absolute > limit).count_nonzero().double())))
            if self.transition_mode == "counter":
                counter = self.codes.counters.setdefault(name, torch.zeros_like(code)) if name not in self.codes.counters else self.codes.counters[name]
                evidence = limited / limit
                new_code = transition(code, evidence, self.rounding_generator(name), bounds,
                                      "counter", counter, threshold, width=width)
            else:
                signal = limited if self.transition_mode == "sr-clipped" else delta
                new_code = transition(code, signal / scale, self.rounding_generator(name), bounds, "sr")
            if interval_point:
                displacement = (new_code.to(torch.int16) - code) * scale
                saturated = (new_code == bounds[0]) | (new_code == bounds[1])
                per_tensor[name] = torch.stack((absolute.mean(), displacement.abs().mean(),
                                                displacement.square().mean(), saturated.float().mean()))
                if name == "embedding.weight":
                    stride = max(1, math.ceil(code.numel() / 128))
                    indices = slice(None, None, stride)
                    sample = torch.stack((code.flatten()[indices].float(), weight.grad.flatten()[indices],
                                          moment.flatten()[indices], variance.flatten()[indices],
                                          delta.flatten()[indices], limited.flatten()[indices],
                                          weight.flatten()[indices]))
                    self.local_samples[step] = {"scale": scale, "bounds": list(bounds), "lr": rate,
                                                "width": width, "threshold": threshold,
                                                "fixed_tensor_sample": sample.cpu().tolist()}
            self.codes.q[name] = new_code
            weight.grad = None
        records = super().discrete_step({name: value for name, value in weights.items()
                                         if name not in self.tensor_bounds}, rate, diagnostic)
        if interval_point:
            keys = ("proposal_mean_abs", "actual_mean_abs", "actual_mean_squared", "saturated_fraction")
            records.update({name: dict(zip(keys, values, strict=True)) for name, values in
                            zip(per_tensor, torch.stack(list(per_tensor.values())).cpu().tolist(), strict=True)})
            total, lost, count = self.interval.cpu().tolist()
            records["adam_signal_interval"] = {"proposal_l1": total, "clipped_l1": lost,
                                               "lost_l1_fraction": lost / total if total else 0.,
                                               "clipped_elements": int(count)}
            records["fixed_common_signal"] = self.local_samples.pop(step)
            self.interval.zero_()
        return records

    def state(self):
        state = super().state()
        state.update(matrix_adam_moments=self.matrix_moments, adam_signal_interval=self.interval,
                     adam_signal_transition=self.transition_mode)
        return state

    def restore(self, state):
        super().restore(state)
        if state["adam_signal_transition"] != self.transition_mode:
            raise ValueError("AdamW transition changed across resume")
        self.matrix_moments = {k: tuple(t.to(self.device, copy=True) for t in v)
                               for k, v in state["matrix_adam_moments"].items()}
        self.interval.copy_(state["adam_signal_interval"])

    def capacity(self):
        result = super().capacity()
        result.update(memory({"matrix_adam_moments": self.matrix_moments,
                              "adam_signal_interval": self.interval}))
        return result
