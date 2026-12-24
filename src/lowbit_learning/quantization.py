"""The integer code is authoritative. Decode tensors for the current operation."""

import torch
from torch.func import functional_call

from .state_transition import transition


class Codes:
    def __init__(self, model, scales, centers, bounds, seed):
        self.scales, self.centers, self.bounds = scales, centers, bounds
        self.layout = {name: tensor.shape for name, tensor in model.named_parameters()}
        self.q = {name: ((p.detach() - centers.get(name, 0.))/scales[name]).round().clamp(*bounds).to(torch.int8)
                  for name, p in model.named_parameters()}
        self.buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
        self.model = model.to_empty(device="meta")
        self.rng = torch.Generator().manual_seed(seed)
        self.counters = {}

    def decode(self, prefix="", *, gradients=False):
        return {name.removeprefix(prefix): (code.float()*self.scales[name]+self.centers.get(name,0.)).requires_grad_(gradients)
                for name, code in self.q.items() if name.startswith(prefix)}

    def logits(self, tokens, params=None):
        return functional_call(self.model, (self.decode() if params is None else params, self.buffers), (tokens,))

    def apply(self, gradients, rate, *, prefix="", mode="sr", threshold=4):
        for name, grad in gradients.items():
            key = prefix+name
            if mode=="counter" and key not in self.counters:
                self.counters[key]=torch.zeros_like(self.q[key])
            self.q[key]=transition(self.q[key], -rate*grad.detach()/self.scales[key], self.rng, self.bounds,
                                   mode, self.counters.get(key), threshold)

    def checkpoint(self):
        return {"codes":self.q, "counters":self.counters, "rounding_rng":self.rng.get_state()}

    def restore(self, data):
        self.q={k:v.clone() for k,v in data["codes"].items()}
        self.counters={k:v.clone() for k,v in data["counters"].items()}
        self.rng.set_state(data["rounding_rng"])
