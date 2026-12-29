"""BP controls with explicit signal, accumulation rule, and update diagnostics."""

import math

import torch

from .interfaces import LowBit, nll
from .state_transition import transition


def clipped_immediate(code, displacement, rng, bounds, thinning=1):
    probability = displacement.abs().clamp_max(1) / thinning
    evidence = displacement.sign().to(torch.int8) * (torch.rand(code.shape, generator=rng, device=code.device) < probability)
    return (code.to(torch.int16) + evidence).clamp(*bounds).to(torch.int8)


class CounterStudy(LowBit):
    def __init__(self, config, seed, rate, method):
        super().__init__(config, seed, rate, method)
        self.setting = config["counter_study"]["methods"][method]
        self.threshold = self.setting.get("threshold", 4)

    def signal(self, gradient, scale):
        return -self.rate * gradient.detach() / scale

    def gradients(self, batch):
        params = self.codes.decode(gradients=True)
        loss = nll(self.codes.logits(batch[:, :-1], params), batch[:, 1:])
        return dict(zip(params, torch.autograd.grad(loss, tuple(params.values())), strict=True)), float(loss.detach())

    @torch.no_grad()
    def update(self, gradients):
        changed, counter_nonzero, cancelled, events = 0, 0, 0, 0
        l1, squared_l2 = 0., 0.
        by_parameter = {}
        rule = self.setting["rule"]
        bounds = self.codes.bounds
        for key, grad in gradients.items():
            old = self.codes.q[key]
            scale = self.codes.scales[key]
            proposed = self.signal(grad, scale)
            if rule in ("immediate", "thin"):
                divisor = self.threshold if rule == "thin" else 1
                new = clipped_immediate(old, proposed, self.codes.rng, bounds, divisor)
            else:
                counter = None
                if rule == "counter":
                    if key not in self.codes.counters:
                        self.codes.counters[key] = torch.zeros_like(old)
                    counter = self.codes.counters[key]
                    prior = counter.clone()
                new = transition(old, proposed, self.codes.rng, bounds, rule, counter, self.threshold)
                if counter is not None:
                    counter_nonzero += int(counter.count_nonzero())
                    limit = ((old == bounds[0]) & (proposed < 0)) | ((old == bounds[1]) & (proposed > 0))
                    cancelled += int(((counter.abs() < prior.abs()) & (prior * proposed < 0) & ~limit).sum())
                    events += int((new != old).sum())
            delta = (new.to(torch.int16) - old).float().abs()
            moved = int(delta.count_nonzero())
            changed += moved
            l1 += float(delta.sum()) * scale
            squared_l2 += float(delta.square().sum()) * scale**2
            by_parameter[key] = moved
            self.codes.q[key] = new
        return {"changed": changed, "l1": l1, "l2": math.sqrt(squared_l2),
                "counter_nonzero": counter_nonzero, "cancellations": cancelled,
                "counter_moves": events, "changed_by_parameter": by_parameter}

    def step(self, batch):
        gradients, loss = self.gradients(batch)
        statistics = self.update(gradients)
        return {"full_f": 1, "full_b": 1, "loss": loss, **statistics}
