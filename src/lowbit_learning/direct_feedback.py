"""Fixed token-wise feedback with block-local differentiation or algebraic updates."""

import math

import torch
from torch.nn import functional as F

from .blocks import block, embedding, flat, head, local_grad, residual, trace
from .interfaces import LowBit, nll


class Feedback(LowBit):
    def __init__(self, config, seed, rate, method):
        super().__init__(config, seed, rate, method)
        spec = config["ref"]["model"]
        self.rank = self.options(config)["rank"]
        self.vocab = spec["vocab"]
        self.spec = spec
        self.projection = {}
        self.feedback_rng = torch.Generator().manual_seed(seed + 53617)
        self.shuffle_rng = torch.Generator().manual_seed(seed + 53643)

    @staticmethod
    def options(config):
        return config["feedback"]

    def add_path(self, key, width):
        if self.method == "C-dense":
            self.projection[key] = (torch.randn(self.vocab, width, generator=self.feedback_rng) /
                                    math.sqrt(self.vocab),)
        else:
            self.projection[key] = (
                torch.randn(self.vocab, self.rank, generator=self.feedback_rng) / math.sqrt(self.vocab),
                torch.randn(self.rank, width, generator=self.feedback_rng) / math.sqrt(self.rank),
            )

    def auxiliary(self):
        return {"projection": self.projection, "shuffle_rng": self.shuffle_rng.get_state()}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.projection = state["auxiliary"]["projection"]
        self.shuffle_rng.set_state(state["auxiliary"]["shuffle_rng"])

    def project(self, errors, key):
        for factor in self.projection[key]:
            errors = errors @ factor
        return errors

    def projection_flops(self, tokens):
        return 2 * tokens * sum(factor.numel() for path in self.projection.values() for factor in path)


class BlockFeedback(Feedback):
    def __init__(self, config, seed, rate, method):
        super().__init__(config, seed, rate, method)
        self.add_path("embedding", self.spec["width"])
        for index in range(self.spec["layers"]):
            self.add_path(str(index), self.spec["width"])

    def signal(self, batch):
        tokens, labels = batch[:, :-1], batch[:, 1:]
        states, logits = trace(self.codes, tokens)
        errors = residual(logits, labels)
        if self.method == "C-shuffle":
            order = torch.randperm(labels.numel(), generator=self.shuffle_rng)
            errors = flat(errors)[order].reshape_as(errors)
        params = self.codes.decode("embedding.", gradients=True)
        hidden = embedding(self.codes, tokens, params)
        objective = (hidden * self.project(errors, "embedding")).sum() / labels.numel()
        gradients = {"embedding.weight": local_grad(objective, params)["weight"]}
        for index, previous in enumerate(states[:-1]):
            prefix = f"blocks.{index}."
            params = self.codes.decode(prefix, gradients=True)
            hidden = block(self.codes, index, previous.detach(), params)
            objective = (hidden * self.project(errors, str(index))).sum() / labels.numel()
            gradients.update({prefix + key: value for key, value in local_grad(objective, params).items()})
        params = self.codes.decode("norm.", gradients=True)
        output = self.codes.decode("output.", gradients=True)
        loss = nll(head(self.codes, states[-1].detach(), params, output), labels)
        head_params = {f"norm.{k}": value for k, value in params.items()} | {
                       f"output.{k}": value for k, value in output.items()}
        gradients.update(local_grad(loss, head_params))
        return gradients, float(loss.detach())

    def step(self, batch):
        gradients, loss = self.signal(batch)
        mode = "counter" if self.method == "C-counter" else "sr"
        self.codes.apply(gradients, self.rate, mode=mode)
        tokens = batch.shape[0] * (batch.shape[1] - 1)
        width, layers, inner = (self.spec[key] for key in ("width", "layers", "ff_width"))
        block_flops = tokens * layers * (8 * width**2 + 4 * width * inner +
                                        4 * width * (batch.shape[1] - 1))
        output_flops = 2 * tokens * width * self.vocab
        return {"full_f": 1, "local_f": layers + 2, "local_b": layers + 2,
                "projected_paths": len(self.projection), "loss": loss,
                "estimated_flops": self.projection_flops(tokens) + 3 * (block_flops + output_flops)}


def affine(x, params, name):
    return F.linear(x, params[name + ".weight"], params[name + ".bias"])


def layer_norm(x, params, name, eps):
    unit = F.layer_norm(x, (x.shape[-1],), eps=eps)
    return unit * params[name + "weight"] + params[name + "bias"], unit


class MatrixFeedback(Feedback):
    """A and C share the same activations, error projections and update point."""

    def __init__(self, config, seed, rate, method):
        super().__init__(config, seed, rate, method)
        for name, q in self.codes.q.items():
            if name != "output.weight" and (q.ndim == 2 or "norm" in name and name.endswith(".weight")):
                self.add_path(name, self.spec["width"] if name == "embedding.weight" else q.shape[0])

    @torch.no_grad()
    def forward_inputs(self, tokens):
        hidden = embedding(self.codes, tokens, self.codes.decode("embedding."))
        activations, units = {}, {}
        for index, module in enumerate(self.codes.model.blocks):
            prefix = f"blocks.{index}."
            params = self.codes.decode(prefix)
            x, units[prefix + "norm1.weight"] = layer_norm(hidden, params, "norm1.", module.norm1.eps)
            activations[prefix + "self_attn.in_proj_weight"] = x
            qkv = F.linear(x, params["self_attn.in_proj_weight"], params["self_attn.in_proj_bias"])
            batch, length, width = x.shape
            shape = (batch, length, self.spec["heads"], width // self.spec["heads"])
            query, key, value = (part.reshape(shape).transpose(1, 2) for part in qkv.chunk(3, dim=-1))
            context = F.scaled_dot_product_attention(query, key, value, is_causal=True)
            context = context.transpose(1, 2).reshape(batch, length, width)
            activations[prefix + "self_attn.out_proj.weight"] = context
            hidden = hidden + affine(context, params, "self_attn.out_proj")
            x, units[prefix + "norm2.weight"] = layer_norm(hidden, params, "norm2.", module.norm2.eps)
            activations[prefix + "linear1.weight"] = x
            x = affine(x, params, "linear1").relu()
            activations[prefix + "linear2.weight"] = x
            hidden = hidden + affine(x, params, "linear2")
        x, units["norm.weight"] = layer_norm(hidden, self.codes.decode("norm."), "", self.codes.model.norm.eps)
        activations["output.weight"] = x
        out = self.codes.decode("output.")
        return F.linear(x, out["weight"], out["bias"]), activations, units

    @torch.no_grad()
    def signal(self, batch):
        tokens, labels = batch[:, :-1], batch[:, 1:]
        logits, activations, units = self.forward_inputs(tokens)
        r = residual(logits, labels)
        gradients, rows = {}, {}
        for name, x in activations.items():
            error = r if name == "output.weight" else self.project(r, name)
            gradients[name] = (flat(error).T @ flat(x)) / labels.numel()
            gradients[name.removesuffix("weight") + "bias"] = flat(error).mean(0)
            rows[name] = flat(x)
        for name, x in units.items():
            error = self.project(r, name)
            gradients[name] = flat(x * error).mean(0)
            gradients[name.removesuffix("weight") + "bias"] = flat(error).mean(0)
        weight = torch.zeros(self.codes.q["embedding.weight"].shape)
        error = self.project(r, "embedding.weight")
        weight.index_add_(0, tokens.reshape(-1), flat(error) / labels.numel())
        gradients["embedding.weight"] = weight
        return gradients, rows, float(nll(logits, labels))

    def update(self, gradients, rows):
        self.codes.apply(gradients, self.rate)

    def step(self, batch):
        gradients, rows, loss = self.signal(batch)
        self.update(gradients, rows)
        tokens = batch.shape[0] * (batch.shape[1] - 1)
        return {"full_f": 1, "projected_paths": len(self.projection), "loss": loss,
                "estimated_flops": self.projection_flops(tokens) +
                                   2 * tokens * sum(gradients[name].numel() for name in rows)}
