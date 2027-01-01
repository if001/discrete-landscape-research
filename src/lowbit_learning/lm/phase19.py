"""Fixed-grid P15 with paired random streams and optional vector-only AdamW."""

import torch

from ..accounting import memory
from ..quantization import encode
from .learning import BOUNDS, WEIGHT_DECAY, Learner


class MatchedDiscreteLearner(Learner):
    def __init__(self, *args, vector_rate=None, warmup=8, **kwargs):
        super().__init__(*args, **kwargs)
        if self.codes is None or self.matrix_pulse is None or self.matrix_dynamics:
            raise ValueError("Matched discrete comparisons require ordinary fine-grid P15")
        seed = self.codes.rng.initial_seed()
        self.generators = {name: torch.Generator(device=self.device).manual_seed(seed + 190000 + i)
                           for i, name in enumerate(self.codes.layout)}
        self.vector_rate = vector_rate
        self.warmup = warmup
        self.update_count = 0
        self.vector_master = {}
        self.vector_optimizer = None
        if vector_rate is not None:
            for name in self.codes.layout:
                if name not in self.tensor_bounds:
                    code = self.codes.q.pop(name)
                    self.vector_master[name] = torch.nn.Parameter(
                        code.float() * self.scales[name] + self.centers.get(name, 0.))
            self.vector_optimizer = torch.optim.AdamW(
                list(self.vector_master.values()), lr=vector_rate, weight_decay=WEIGHT_DECAY,
                fused=self.device.type == "cuda")

    def rounding_generator(self, name):
        return self.generators[name]

    def discrete_weights(self, *, gradients):
        weights = super().discrete_weights(gradients=gradients)
        for name, master in self.vector_master.items():
            scale, center = self.scales[name], self.centers.get(name, 0.)
            quantized = encode(master.detach(), scale, center, BOUNDS)
            weights[name] = (quantized.float() * scale + center).requires_grad_(gradients)
        return {name: weights[name] for name in self.codes.layout}

    def logits(self, tokens, weights=None, *, position_offset=0):
        if weights is None and self.vector_master:
            weights = self.discrete_weights(gradients=False)
        return super().logits(tokens, weights, position_offset=position_offset)

    @torch.no_grad()
    def discrete_step(self, weights, rate, diagnostic=False):
        self.update_count += 1
        if self.vector_optimizer is None:
            return super().discrete_step(weights, rate, diagnostic)
        records = super().discrete_step(
            {name: value for name, value in weights.items() if name not in self.vector_master},
            rate, diagnostic)
        self.vector_optimizer.param_groups[0]["lr"] = self.vector_rate * min(
            1., self.update_count / max(1, self.warmup))
        for name, master in self.vector_master.items():
            master.grad = weights[name].grad
            weights[name].grad = None
        self.vector_optimizer.step()
        self.vector_optimizer.zero_grad(set_to_none=True)
        for name, master in self.vector_master.items():
            scale, center = self.scales[name], self.centers.get(name, 0.)
            master.clamp_(center + BOUNDS[0] * scale, center + BOUNDS[1] * scale)
        return records

    def state(self):
        state = super().state()
        state.update(phase19_update_count=self.update_count,
                     phase19_rng={name: rng.get_state() for name, rng in self.generators.items()})
        if self.vector_optimizer is not None:
            state["vector_master"] = self.vector_master
            state["vector_optimizer"] = self.vector_optimizer.state_dict()
        return state

    @torch.no_grad()
    def restore(self, state):
        super().restore(state)
        self.update_count = state["phase19_update_count"]
        for name, rng in self.generators.items():
            rng.set_state(state["phase19_rng"][name].cpu())
        if self.vector_optimizer is not None:
            for name, master in self.vector_master.items():
                master.copy_(state["vector_master"][name])
            self.vector_optimizer.load_state_dict(state["vector_optimizer"])

    def capacity(self):
        size = super().capacity()
        size.update(memory({"parameter_rng": [rng.get_state() for rng in self.generators.values()],
                            "vector_master": self.vector_master,
                            "vector_optimizer": self.vector_optimizer.state_dict()
                            if self.vector_optimizer is not None else None}))
        return size
