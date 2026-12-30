"""A pre-norm decoder with causal attention and independent embeddings."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, ff_width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.up = nn.Linear(width, ff_width)
        self.down = nn.Linear(ff_width, width)

    def forward(self, h):
        batch, length, width = h.shape
        shape = (batch, length, self.heads, width // self.heads)
        q, k, v = (x.reshape(shape).transpose(1, 2) for x in self.qkv(self.norm1(h)).chunk(3, dim=-1))
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.attention_out(attention.transpose(1, 2).reshape(batch, length, width))
        return h + self.down(self.up(self.norm2(h)).relu())


class Decoder(nn.Module):
    def __init__(self, layers, width, ff_width, heads, context, vocab):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, ff_width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab)
        positions = torch.arange(context, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.) / width))
        table = torch.empty(context, width)
        table[:, 0::2] = (positions * frequencies).sin()
        table[:, 1::2] = (positions * frequencies).cos()
        self.register_buffer("positions", table)
        self.apply(self._initialize)

    @staticmethod
    @torch.no_grad()
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.normal_(std=0.02)
            if getattr(module, "bias", None) is not None:
                module.bias.zero_()

    def forward(self, tokens, *, position_offset=0):
        positions = self.positions[position_offset:position_offset + tokens.shape[1]]
        h = self.embedding(tokens) + positions
        for block in self.blocks:
            h = block(h)
        return self.output(self.norm(h))
