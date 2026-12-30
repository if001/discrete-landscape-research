"""The integer code is authoritative. Decode tensors for the current operation."""

import torch
from torch.func import functional_call

from .state_transition import transition


def encode(value, scale, center, bounds):
    return ((value.detach() - center) / scale).round().clamp(*bounds).to(torch.int8)


class Codes:
    def __init__(self, model, scales, centers, bounds, seed, *, tensor_bounds=None):
        self.scales, self.centers, self.bounds = scales, centers, bounds
        self.layout = {name: tensor.shape for name, tensor in model.named_parameters()}
        self.tensor_bounds = {} if tensor_bounds is None else tensor_bounds
        self.q = {name: encode(p, scales[name], centers.get(name, 0.), self.tensor_bounds.get(name, bounds))
                  for name, p in model.named_parameters()}
        self.buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
        self.model = model.to_empty(device="meta")
        self.rng = torch.Generator(device=next(iter(self.q.values())).device).manual_seed(seed)
        self.counters = {}

    def decode(self, prefix="", *, gradients=False):
        return {name.removeprefix(prefix): (code.float()*self.scales[name]+self.centers.get(name,0.)).requires_grad_(gradients)
                for name, code in self.q.items() if name.startswith(prefix)}

    def logits(self, tokens, params=None, **forward_options):
        return functional_call(self.model, (self.decode() if params is None else params, self.buffers),
                               (tokens,), forward_options)

    def apply(self, gradients, rate, *, prefix="", mode="sr", threshold=4):
        for name, grad in gradients.items():
            key = prefix+name
            if mode=="counter" and key not in self.counters:
                self.counters[key]=torch.zeros_like(self.q[key])
            self.q[key]=transition(self.q[key], -rate*grad.detach()/self.scales[key], self.rng, self.tensor_bounds.get(key, self.bounds),
                                   mode, self.counters.get(key), threshold)

    def checkpoint(self):
        return {"codes":self.q, "counters":self.counters, "rounding_rng":self.rng.get_state()}

    def restore(self, data):
        self.q = {k: v.to(self.rng.device, copy=True) for k, v in data["codes"].items()}
        self.counters = {k: v.to(self.rng.device, copy=True) for k, v in data["counters"].items()}
        self.rng.set_state(data["rounding_rng"].cpu())
