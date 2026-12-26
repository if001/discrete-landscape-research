"""Fixed-capacity diagonal quadratic energy per linear map."""

import torch

from .direct_feedback import MatrixFeedback


def accumulate(a, b, prior, count):
    if prior is not None:
        seen, old_a, old_b, scale = prior
        fraction = count / (seen + count)
        a = old_a.lerp(a, fraction)
        b = (old_b.float() * scale).lerp(b, fraction)
        count += seen
    scale = b.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    return count, a, (b / scale).round().clamp(-127, 127).to(torch.int8), scale


def closest_code(current, a, b, scale, center, bounds):
    eligible = a > 1e-10
    target = ((b / a.clamp_min(1e-10) - center) / scale).round()
    delta = (target - current).clamp(-1, 1)
    return (current + torch.where(eligible, delta, 0)).clamp(*bounds).to(torch.int8)


class FieldLearning(MatrixFeedback):
    def __init__(self, config, seed, rate, method):
        super().__init__(config, seed, rate, method)
        self.fields = {}

    def auxiliary(self):
        return super().auxiliary() | {"field": self.fields}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.fields = dict(state["auxiliary"]["field"])

    @torch.no_grad()
    def update(self, gradients, rows):
        for name, x in rows.items():
            q = self.codes.q[name]
            scale, center = self.codes.scales[name], self.codes.centers.get(name, 0.)
            current = q.float() * scale + center
            a = x.square().mean(0)
            b = current * a - self.rate * gradients[name]
            state = accumulate(a, b, self.fields.get(name), x.shape[0])
            if self.method == "A-accumulate":
                self.fields[name] = state
            _, a, b, b_scale = state
            self.codes.q[name] = closest_code(q, a, b.float() * b_scale, scale, center, self.codes.bounds)
        self.codes.apply({name: grad for name, grad in gradients.items() if name not in rows}, self.rate)

    def step(self, batch):
        info = super().step(batch)
        info["field_parameters"] = sum(code.numel() for name, code in self.codes.q.items()
                                       if name != "embedding.weight" and code.ndim == 2)
        info["estimated_flops"] += 8 * info["field_parameters"]
        return info
