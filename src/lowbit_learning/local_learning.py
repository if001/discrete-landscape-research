"""Stream local CE and discard each block's graph after its update."""

import math

import torch
from torch.nn import functional as F

from .blocks import block, embedding, head, local_grad
from .interfaces import LowBit, nll


class LocalCE(LowBit):
    def __init__(self, config, seed, rate, method):
        super().__init__(config, seed, rate, method)
        self.spec = config["ref"]["model"]
        width, vocab, self.rank = self.spec["width"], self.spec["vocab"], 4
        rng = torch.Generator().manual_seed(seed + 53817)
        self.heads = [{"down": torch.randn(self.rank, width, generator=rng) / math.sqrt(width),
                       "up": torch.randn(vocab, self.rank, generator=rng) / math.sqrt(self.rank),
                       "bias": torch.zeros(vocab)} for _ in self.codes.model.blocks]

    def auxiliary(self):
        return {"heads": self.heads}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.heads = list(state["auxiliary"]["heads"])

    def block_step(self, index, input_value, labels):
        prefix = f"blocks.{index}."
        params = self.codes.decode(prefix, gradients=True)
        embedding_params = {}
        if index == 0:
            embedding_params = self.codes.decode("embedding.", gradients=True)
            input_value = embedding(self.codes, input_value, embedding_params)
        hidden = block(self.codes, index, input_value, params)
        aux = {key: value.detach().requires_grad_(True) for key, value in self.heads[index].items()}
        logits = F.linear(F.linear(hidden, aux["down"]), aux["up"], aux["bias"])
        loss = nll(logits, labels)
        parameters = ({prefix + key: value for key, value in params.items()} |
                      {"embedding." + key: value for key, value in embedding_params.items()} |
                      {"aux." + key: value for key, value in aux.items()})
        gradients = local_grad(loss, parameters)
        self.codes.apply({key: value for key, value in gradients.items() if not key.startswith("aux.")},
                         self.rate)
        self.heads[index] = {key: value.detach() - 0.1 * gradients["aux." + key]
                             for key, value in aux.items()}
        return hidden.detach(), float(loss.detach())

    def step(self, batch):
        hidden, labels = batch[:, :-1], batch[:, 1:]
        losses = []
        for index in range(self.spec["layers"]):
            hidden, loss = self.block_step(index, hidden, labels)
            losses.append(loss)
        norm = self.codes.decode("norm.", gradients=True)
        output = self.codes.decode("output.", gradients=True)
        loss = nll(head(self.codes, hidden, norm, output), labels)
        params = {f"norm.{key}": value for key, value in norm.items()} | {
                  f"output.{key}": value for key, value in output.items()}
        self.codes.apply(local_grad(loss, params), self.rate)
        layers, width, inner, vocab = (self.spec[key] for key in ("layers", "width", "ff_width", "vocab"))
        block_work = layers * (8 * width**2 + 4 * width * inner + 4 * width * labels.shape[1])
        output_work = 2 * width * vocab + 2 * layers * self.rank * (width + vocab)
        return {"full_f": 1, "local_b": layers + 1, "loss": float(loss.detach()), "block_losses": losses,
                "estimated_flops": labels.numel() * (2 * block_work + 2 * output_work +
                                                    2 * layers * self.rank * (width + vocab))}
