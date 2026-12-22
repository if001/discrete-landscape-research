"""Exact cached evaluation of an untied final linear projection."""

import torch
from torch import nn
from torch.nn import functional as F


class FinalProjectionCache:
    """Bind hidden states to one batch and one model version."""

    @torch.no_grad()
    def __init__(self, model, tokens, head):
        if model.training or not isinstance(head, nn.Linear):
            raise ValueError("Partial evaluation requires an evaluation-mode model and a linear head")
        names = [name for name, param in model.named_parameters(remove_duplicate=False) if param is head.weight]
        if len(names) != 1:
            raise ValueError("The final weight must be untied")
        hidden = []
        with Hook(head, hidden):
            self.baseline = model(tokens[:, :-1])
        if len(hidden) != 1:
            raise ValueError("The final head must be called once")
        self.hidden = hidden[0]
        self.labels = tokens[:, 1:].reshape(-1).clone()
        self.head = head
        self.model = model
        self.versions = tuple((id(t), t._version) for t in self._tensors())

    def _tensors(self):
        yield from self.model.parameters()
        yield from self.model.buffers()

    @torch.no_grad()
    def loss(self, rows, columns, increments):
        if self.model.training or self.versions != tuple((id(t), t._version) for t in self._tensors()):
            raise ValueError("The model changed after the hidden states were cached")
        delta = torch.zeros_like(self.head.weight)
        delta[rows, columns] = increments
        logits = self.baseline + F.linear(self.hidden, delta)
        return float(F.cross_entropy(logits.flatten(0, 1), self.labels))


class Hook:
    def __init__(self, module, destination):
        self.handle = module.register_forward_pre_hook(lambda _, args: destination.append(args[0].detach()))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.handle.remove()
