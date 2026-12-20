import math
from contextlib import contextmanager
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


class Decoder(nn.Module):
    def __init__(self, layers, width, heads, ff_width, context, vocab):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        position = torch.arange(context).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
        encoding = torch.zeros(context, width)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency[: width // 2])
        self.register_buffer("positions", encoding)
        self.register_buffer("causal", torch.ones(context, context, dtype=torch.bool).triu(1))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, heads, ff_width, dropout=0, batch_first=True, norm_first=True
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab)

    def forward(self, tokens):
        length = tokens.shape[1]
        hidden = self.embedding(tokens) + self.positions[:length]
        for block in self.blocks:
            hidden = block(hidden, src_mask=self.causal[:length, :length], is_causal=True)
        return self.output(self.norm(hidden))


def periodic_data(count, context, vocab, seed):
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(vocab, (count, 1), generator=generator)
    return (starts + torch.arange(context + 1)) % vocab


def token_loss(model, batch, reduction="mean"):
    logits = model(batch[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1), reduction=reduction)


@torch.no_grad()
def evaluate(model, data, batch_size):
    was_training = model.training
    model.eval()
    try:
        total = sum(
            token_loss(model, batch, reduction="sum").item()
            for batch in data.split(batch_size)
        )
    finally:
        model.train(was_training)
    return total / (len(data) * (data.shape[1] - 1))


class DiscreteWeights:
    def __init__(self, model, minimum, maximum, *, scales=None):
        self.parameters = {
            name: param for name, param in model.named_parameters() if param.ndim == 2
        }
        if scales is not None and (
            scales.keys() != self.parameters.keys()
            or not all(math.isfinite(scale) and scale > 0 for scale in scales.values())
        ):
            raise ValueError("Fixed scales must be positive and cover every discrete matrix")
        self.minimum = minimum
        self.maximum = maximum
        self.scales = {}
        self.codes = {}
        self.clipped = 0
        count = 0
        for name, param in self.parameters.items():
            values = param.detach()
            scale = (values.abs().max().item() / maximum or 1.0) if scales is None else scales[name]
            self.scales[name] = scale
            rounded = (values / scale).round()
            self.clipped += ((rounded < minimum) | (rounded > maximum)).sum().item()
            count += values.numel()
            self.codes[name] = rounded.clamp(minimum, maximum).to(torch.int8)
        self.clipping_rate = self.clipped / count

    @contextmanager
    @torch.no_grad()
    def applied(self, changes=()):
        for name, coordinate, code in changes:
            if name not in self.codes or not self.minimum <= code <= self.maximum:
                raise ValueError(f"Invalid discrete state for {name}: {code}")
        originals = {name: param.detach().clone() for name, param in self.parameters.items()}
        try:
            for name, param in self.parameters.items():
                param.copy_(self.codes[name].to(param.dtype) * self.scales[name])
            for name, coordinate, code in changes:
                self.parameters[name][coordinate] = code * self.scales[name]
            yield
        finally:
            for name, param in self.parameters.items():
                param.copy_(originals[name])


def loss_grid(model, discrete, coordinates, states, data, batch_size):
    losses = []
    for codes in product(states, repeat=len(coordinates)):
        changes = [
            (name, coordinate, code)
            for (name, coordinate), code in zip(coordinates, codes, strict=True)
        ]
        with discrete.applied(changes):
            losses.append(evaluate(model, data, batch_size))
    return losses
