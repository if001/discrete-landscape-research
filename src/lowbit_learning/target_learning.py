"""Detached block targets using identity or a learned rank-four correction."""

import math

import torch
from torch.nn import functional as F

from .blocks import block, embedding, flat, head, local_grad, residual, trace
from .interfaces import LowBit, nll


def inverse(hidden, params):
    return hidden + F.linear(F.linear(hidden, params["down"]).tanh(), params["up"])


def difference_target(before, after, target, params):
    if params is None:
        return before + target - after
    return before + inverse(target, params) - inverse(after, params)


class Targets(LowBit):
    def __init__(self, config, seed, rate, method):
        super().__init__(config, seed, rate, method)
        self.spec = config["ref"]["model"]
        width = self.spec["width"]
        self.inverses = []
        self.rng = torch.Generator().manual_seed(seed + 53517)
        if method == "B-lowrank":
            for _ in range(self.spec["layers"]):
                self.inverses.append({"down": torch.randn(4, width, generator=self.rng) / math.sqrt(width),
                                      "up": torch.zeros(width, 4)})

    def auxiliary(self):
        return {"inverse": self.inverses, "shuffle_rng": self.rng.get_state()}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.inverses = list(state["auxiliary"]["inverse"])
        self.rng.set_state(state["auxiliary"]["shuffle_rng"])

    @torch.no_grad()
    def targets(self, states, logits, labels):
        logits_delta = -residual(logits, labels)
        if self.method == "B-shuffle":
            order = torch.randperm(labels.numel(), generator=self.rng)
            logits_delta = flat(logits_delta)[order].reshape_as(logits_delta)
        target = states[-1] + logits_delta @ self.codes.decode("output.")["weight"]
        all_targets = [target]
        for index in range(len(states) - 2, -1, -1):
            mapper = self.inverses[index] if self.inverses else None
            all_targets.append(difference_target(states[index], states[index+1], all_targets[-1], mapper))
        return list(reversed(all_targets))

    def update_inverse(self, index, before, after):
        params = {key: value.detach().requires_grad_(True) for key, value in self.inverses[index].items()}
        reconstruction = inverse(after.detach(), params)
        loss = F.mse_loss(reconstruction, before.detach())
        gradients = local_grad(loss, params)
        self.inverses[index] = {key: value.detach() - 0.1 * gradients[key] for key, value in params.items()}
        return float(loss.detach())

    def step(self, batch):
        tokens, labels = batch[:, :-1], batch[:, 1:]
        states, logits = trace(self.codes, tokens)
        targets = self.targets(states, logits, labels)
        count = labels.numel()
        embedding_params = self.codes.decode("embedding.", gradients=True)
        x = embedding(self.codes, tokens, embedding_params)
        self.codes.apply(local_grad((x - targets[0]).square().sum() / (2 * count), embedding_params),
                         self.rate, prefix="embedding.")
        reconstruction = []
        target_errors = []
        for index, previous in enumerate(states[:-1]):
            prefix = f"blocks.{index}."
            params = self.codes.decode(prefix, gradients=True)
            hidden = block(self.codes, index, previous.detach(), params)
            loss = (hidden - targets[index + 1]).square().sum() / (2 * count)
            self.codes.apply(local_grad(loss, params), self.rate, prefix=prefix)
            target_errors.append(float(loss.detach()))
            if self.inverses:
                reconstruction.append(self.update_inverse(index, previous, states[index + 1]))
        norm = self.codes.decode("norm.", gradients=True)
        output = self.codes.decode("output.", gradients=True)
        loss = nll(head(self.codes, states[-1].detach(), norm, output), labels)
        params = {f"norm.{key}": value for key, value in norm.items()} | {
                  f"output.{key}": value for key, value in output.items()}
        self.codes.apply(local_grad(loss, params), self.rate)
        layers, width, inner = (self.spec[key] for key in ("layers", "width", "ff_width"))
        decoder = layers * (8 * width**2 + 4 * width * inner + 4 * width * tokens.shape[1])
        output_work = 2 * width * self.spec["vocab"]
        inverse_work = len(self.inverses) * 2 * width * 4 * 2 * 5
        return {"full_f": 1, "local_f": layers + 2 + 5 * len(self.inverses),
                "local_b": layers + 2 + len(self.inverses), "loss": float(loss.detach()),
                "target_errors": target_errors, "inverse_errors": reconstruction,
                "estimated_flops": count * (3 * decoder + 4 * output_work + inverse_work)}
