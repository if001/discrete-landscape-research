"""Represent the update signal after the FP32 backward pass."""

import torch

from .counter_study import CounterStudy


def symmetric_gradient(gradient, bits):
    maximum = (1 << (bits - 1)) - 1
    scale = gradient.abs().amax() / maximum
    step = torch.where(scale > 0, scale, 1.)
    codes = (gradient / step).round().clamp(-maximum, maximum).to(torch.int8)
    return codes.float() * scale


def nearest_probability(probability, levels):
    representatives = probability.new_tensor(levels)
    cuts = (representatives[1:] + representatives[:-1]) / 2
    return representatives[torch.bucketize(probability.contiguous(), cuts)]


def update_signal(gradient, lattice_scale, rate, options):
    original = -rate * gradient / lattice_scale
    representation = options["signal"]
    if representation == "fp32":
        return original
    if representation == "grad":
        return -rate * symmetric_gradient(gradient, options["signal_bits"]) / lattice_scale
    probabilities = original.abs().clamp_max(1)
    if representation == "prob":
        return original.sign() * nearest_probability(probabilities, options["levels"])
    if representation == "group":
        return original.sign() * probabilities.mean()
    return original.sign() * options["probability"]


class SignalStudy(CounterStudy):
    def measured_update(self, gradients):
        self.signal_counts = dict.fromkeys(
            ("weights", "sign_matches", "nonzero_to_zero", "source_nonzero", "source_clipped",
             "signal_zero", "prob_abs_error", "nominal_bits"), 0)
        result = self.update(gradients)
        result["signal_counts"] = self.signal_counts
        del self.signal_counts
        return result

    def step(self, batch):
        gradients, loss = self.gradients(batch)
        return {"full_f": 1, "full_b": 1, "loss": loss, **self.measured_update(gradients)}

    def signal(self, gradient, scale):
        original = -self.rate * gradient.detach() / scale
        direction = update_signal(gradient.detach(), scale, self.rate, self.setting)
        if hasattr(self, "signal_counts"):
            counts = self.signal_counts
            n = gradient.numel()
            counts["weights"] += n
            source_nonzero = original != 0
            zero = direction == 0
            counts["source_nonzero"] += int(source_nonzero.sum())
            counts["sign_matches"] += int((source_nonzero & (original.sign() == direction.sign())).sum())
            counts["nonzero_to_zero"] += int((source_nonzero & zero).sum())
            counts["signal_zero"] += int(zero.sum())
            counts["source_clipped"] += int((original.abs() > 1).sum())
            counts["prob_abs_error"] += float((direction.abs().clamp_max(1) - original.abs().clamp_max(1)).abs().sum())
            counts["nominal_bits"] += n * self.setting["signal_bits"] + self.setting.get("scale_bits", 0)
        return direction
