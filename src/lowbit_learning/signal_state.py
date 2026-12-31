"""Transform matrix signals with shared statistics or quantized EMA history."""

import math

import torch
from torch.nn import functional as F


def block_decode(codes, scale, elements):
    return (codes.float() * scale).flatten()[:elements]


def block_encode(values, width, signed):
    flat = values.flatten()
    padding = -flat.numel() % width
    blocks = (F.pad(flat, (0, padding)) if padding else flat).reshape(-1, width)
    limit = 127 if signed else 255
    maximum = blocks.abs().amax(dim=1, keepdim=True) if signed else blocks.amax(dim=1, keepdim=True)
    scale = maximum / limit
    divisor = torch.where(scale > 0, scale, 1.)
    codes = (blocks / divisor).round_().clamp_(-limit if signed else 0, limit)
    return codes.to(torch.int8 if signed else torch.uint8), scale


def relative_power(power, mean):
    return power / torch.where(mean > 0, mean, 1.)


def inverse_gain(power):
    return power.clamp_min_(1e-6).rsqrt_().clamp_(0.25, 4.)


class MatrixSignal:
    def __init__(self, config):
        self.mode = config["mode"]
        if self.mode not in ("A", "B", "C", "D"):
            raise ValueError(f"Unknown matrix signal {self.mode}")
        self.beta = config.get("beta")
        self.block_width = config.get("block_width")
        if self.mode != "A" and (self.beta is None or not 0 <= self.beta < 1):
            raise ValueError("History requires a valid EMA factor")
        if self.mode in ("C", "D") and (type(self.block_width) is not int or self.block_width < 1):
            raise ValueError("Quantized history requires a positive block width")
        self.history = {}

    @torch.no_grad()
    def transform(self, name, h, sample=False):
        n = h.numel()
        stride = max(1, math.ceil(n / 128))
        original = h.flatten()[::stride].clone() if sample else None
        statistics = {}
        gain = None
        if self.mode in ("A", "B"):
            square = h.square()
            row, column = square.mean(dim=1), square.mean(dim=0)
            del square
            if self.mode == "B":
                prior = self.history.get(name)
                if prior is not None:
                    row = prior[0].lerp(row, 1 - self.beta)
                    column = prior[1].lerp(column, 1 - self.beta)
                self.history[name] = (row, column)
            average = row.mean()
            relative = relative_power(row, average)[:, None] * relative_power(column, column.mean())[None, :]
            gain = inverse_gain(relative)
            gain = torch.where(average > 0, gain, 1.)
            out = h.mul_(gain)
        else:
            signed = self.mode == "D"
            prior = self.history.get(name)
            history = torch.zeros_like(h) if prior is None else block_decode(*prior, n).reshape_as(h)
            if signed:
                history.lerp_(h, 1 - self.beta)
            else:
                history.square_().mul_(self.beta).addcmul_(h, h, value=1 - self.beta).sqrt_()
            encoded = block_encode(history, self.block_width, signed)
            self.history[name] = encoded
            decoded = block_decode(*encoded, n).reshape_as(h)
            if sample:
                sampled = decoded.flatten()[::stride]
                stored = history.flatten()[::stride]
                limit = 127 if signed else 255
                codes = encoded[0].flatten()[:n][::stride]
                statistics.update(history_zero_fraction=(codes == 0).float().mean(),
                                  history_endpoint_fraction=(codes.abs() == limit).float().mean(),
                                  quantization_sample_rmse=(sampled - stored).square().mean().sqrt())
            if signed:
                out = decoded
            else:
                decoded.square_()
                average = decoded.mean()
                gain = torch.where(average > 0, inverse_gain(relative_power(decoded, average)), 1.)
                out = h.mul_(gain)
        if sample:
            updated = out.flatten()[::stride]
            active = (original != 0) & (updated != 0)
            statistics["sign_agreement"] = ((original.sign() == updated.sign()) & active).sum() / active.sum().clamp_min(1)
            statistics["sign_samples_with_both_nonzero"] = active.sum()
            if gain is not None:
                selected = gain.flatten()[::stride]
                quantiles = torch.quantile(selected, selected.new_tensor([.1, .5, .9]))
                statistics.update(zip(("gain_p10", "gain_p50", "gain_p90"), quantiles.unbind(), strict=True))
        return out, statistics
