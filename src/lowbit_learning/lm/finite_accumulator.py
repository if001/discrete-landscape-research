"""Combine the finite-state matrix rule with the verified microbatch accumulator."""

import math

from .finite_learner import FiniteStateLearner
from .gradient_accumulator import AccumulatingLearner
from .memory_profile import ProfiledLearner, storages
from .phase19 import MatchedDiscreteLearner


class FiniteOrdinary(FiniteStateLearner, ProfiledLearner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, profiling_mode="profile", **kwargs)

    def additional_storages(self):
        return {"vector_adamw": storages([self.master_weights, self.master_optimizer.state_dict()
                                         if self.master_optimizer is not None else None])}

    def discrete_step(self, weights, rate, diagnostic=False):
        if self.iteration in self.samples:
            self.gradient_trace[self.iteration] = {
                name: w.grad.flatten()[::max(1, math.ceil(w.numel()/16))].cpu().tolist()
                for name,w in weights.items()}
        return super().discrete_step(weights, rate, diagnostic)


class FiniteAccumulation(FiniteStateLearner, AccumulatingLearner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stream_rng = {}
        self.final_vectors = {}

    def additional_storages(self):
        return super().additional_storages() | {
            "vector_adamw": storages([self.master_weights, self.master_optimizer.state_dict()
                                     if self.master_optimizer is not None else None])}

    def step(self, tokens, labels, valid, microbatch, rate, diagnostic=False):
        try:
            return super().step(tokens, labels, valid, microbatch, rate, diagnostic)
        finally:
            self.final_vectors.clear()

    def param_step(self, name, weight, rate, diagnostic):
        if name in self.tensor_bounds:
            result = self.matrix_update(name, weight, rate, diagnostic)
            return {name: result} if diagnostic else {}
        self.final_vectors[name] = weight
        return {}

    def finish_effective_update(self, rate, diagnostic):
        vectors = {name: self.final_vectors[name] for name in self.codes.layout
                   if name in self.final_vectors}
        return MatchedDiscreteLearner.discrete_step(self, vectors, rate, diagnostic)
