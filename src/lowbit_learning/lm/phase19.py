"""Fixed-grid P15 with paired random streams and optional vector-only AdamW."""

import torch

from ..accounting import memory
from ..quantization import encode
from .learning import BOUNDS, WEIGHT_DECAY, Learner


class MatchedDiscreteLearner(Learner):
    def __init__(self, *args, vector_rate=None, warmup=8, master_group="vector", **kwargs):
        super().__init__(*args, **kwargs)
        if self.codes is None or self.matrix_pulse is None or self.matrix_dynamics:
            raise ValueError("Matched discrete comparisons require ordinary fine-grid P15")
        seed = self.codes.rng.initial_seed()
        self.generators = {name: torch.Generator(device=self.device).manual_seed(seed + 190000 + i)
                           for i, name in enumerate(self.codes.layout)}
        if master_group not in ("vector", "matrix"):
            raise ValueError("Unknown master weight group")
        self.master_group = master_group
        self.master_rate = vector_rate
        self.warmup = warmup
        self.update_count = 0
        self.master_weights = {}
        self.master_optimizer = None
        if vector_rate is not None:
            for name in self.codes.layout:
                if (name in self.tensor_bounds) == (master_group == "matrix"):
                    code = self.codes.q.pop(name)
                    self.master_weights[name] = torch.nn.Parameter(
                        code.float() * self.scales[name] + self.centers.get(name, 0.))
            self.master_optimizer = torch.optim.AdamW(
                list(self.master_weights.values()), lr=vector_rate, weight_decay=WEIGHT_DECAY,
                fused=self.device.type == "cuda")

    def rounding_generator(self, name):
        return self.generators[name]

    def discrete_weights(self, *, gradients):
        weights = super().discrete_weights(gradients=gradients)
        for name, master in self.master_weights.items():
            scale, center = self.scales[name], self.centers.get(name, 0.)
            quantized = encode(master.detach(), scale, center, self.tensor_bounds.get(name, BOUNDS))
            weights[name] = (quantized.float() * scale + center).requires_grad_(gradients)
        return {name: weights[name] for name in self.codes.layout}

    def logits(self, tokens, weights=None, *, position_offset=0):
        if weights is None and self.master_weights:
            weights = self.discrete_weights(gradients=False)
        return super().logits(tokens, weights, position_offset=position_offset)

    @torch.no_grad()
    def discrete_step(self, weights, rate, diagnostic=False):
        self.update_count += 1
        if self.master_optimizer is None:
            return super().discrete_step(weights, rate, diagnostic)
        records = super().discrete_step(
            {name: value for name, value in weights.items() if name not in self.master_weights},
            rate, diagnostic)
        self.master_optimizer.param_groups[0]["lr"] = self.master_rate * min(
            1., self.update_count / max(1, self.warmup))
        for name, master in self.master_weights.items():
            master.grad = weights[name].grad
            weights[name].grad = None
        self.master_optimizer.step()
        self.master_optimizer.zero_grad(set_to_none=True)
        for name, master in self.master_weights.items():
            scale, center = self.scales[name], self.centers.get(name, 0.)
            low, high = self.tensor_bounds.get(name, BOUNDS)
            master.clamp_(center + low * scale, center + high * scale)
        return records

    def state(self):
        state = super().state()
        state.update(phase19_update_count=self.update_count,
                     phase19_rng={name: rng.get_state() for name, rng in self.generators.items()})
        if self.master_optimizer is not None:
            state[f"{self.master_group}_master"] = self.master_weights
            state[f"{self.master_group}_optimizer"] = self.master_optimizer.state_dict()
        return state

    @torch.no_grad()
    def restore(self, state):
        super().restore(state)
        self.update_count = state["phase19_update_count"]
        for name, rng in self.generators.items():
            rng.set_state(state["phase19_rng"][name].cpu())
        if self.master_optimizer is not None:
            for name, master in self.master_weights.items():
                master.copy_(state[f"{self.master_group}_master"][name])
            self.master_optimizer.load_state_dict(state[f"{self.master_group}_optimizer"])

    def capacity(self):
        size = super().capacity()
        size.update(memory({"parameter_rng": [rng.get_state() for rng in self.generators.values()],
                            f"{self.master_group}_master": self.master_weights,
                            f"{self.master_group}_optimizer": self.master_optimizer.state_dict()
                            if self.master_optimizer is not None else None}))
        return size
