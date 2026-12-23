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


class DecoderPrefixCache:
    """Reuse only decoder operations strictly before the first changed parameter."""

    @torch.no_grad()
    def __init__(self, model, tokens):
        from landscape.baseline import Decoder

        if type(model) is not Decoder or any(module.training for module in model.modules()):
            raise ValueError("Prefix caching requires the fixed Decoder in evaluation mode")
        if any(not block.norm_first for block in model.blocks):
            raise ValueError("The cached FFN path requires pre-normalized blocks")
        self.model = model
        self.tokens = tokens.clone()
        self.mask = model.causal[:tokens.shape[1], :tokens.shape[1]]
        self.parameters = dict(model.named_parameters())
        aliases = list(model.named_parameters(remove_duplicate=False))
        self.shared = len(aliases) != len(self.parameters)
        self.versions = self._versions()
        hidden = model.embedding(self.tokens) + model.positions[:tokens.shape[1]]
        self.block_input, self.ffn_residual = [], []
        for block in model.blocks:
            self.block_input.append(hidden)
            normalized = block.norm1(hidden)
            self.ffn_residual.append(hidden + block.self_attn(
                normalized, normalized, normalized, attn_mask=self.mask,
                need_weights=False, is_causal=True)[0])
            hidden = block(hidden, src_mask=self.mask, is_causal=True)
        self.norm_input = hidden
        self.output_input = model.norm(hidden)
        self.baseline = model.output(self.output_input)

    def _versions(self):
        model = self.model
        return (tuple((id(p), p._version) for p in (*model.parameters(), *model.buffers())),
                tuple(module.training for module in model.modules()))

    def bytes(self):
        tensors = [*self.block_input, *self.ffn_residual, self.norm_input, self.output_input, self.baseline, self.tokens]
        return sum(t.numel() * t.element_size() for t in tensors)

    @torch.no_grad()
    def logits(self, replacements):
        from torch.func import functional_call

        if self.versions != self._versions():
            raise ValueError("The model changed after the decoder prefix was cached")
        if not replacements:
            return self.baseline, "baseline"
        for name, value in replacements.items():
            original = self.parameters[name]
            if value.shape != original.shape or value.dtype != original.dtype or value.device != original.device:
                raise ValueError("Replacement is incompatible with the fixed model")
        if self.shared or any(name.startswith("embedding.") for name in replacements):
            return functional_call(self.model, replacements, (self.tokens,)), "full"

        def apply(module, prefix, *args, **kwargs):
            values = {name.removeprefix(prefix): p for name, p in replacements.items() if name.startswith(prefix)}
            return functional_call(module, values, args, kwargs) if values else module(*args, **kwargs)

        names = [name.split(".") for name in replacements if name.startswith("blocks.")]
        if not names:
            hidden = apply(self.model.norm, "norm.", self.norm_input) if any(
                name.startswith("norm.") for name in replacements) else self.output_input
            return apply(self.model.output, "output.", hidden), "norm" if hidden is not self.output_input else "head"

        index = min(int(name[1]) for name in names)
        block = self.model.blocks[index]
        prefix = f"blocks.{index}."
        ffn = all(name[2] in ("norm2", "linear1", "linear2") for name in names if int(name[1]) == index)
        if ffn:
            residual = self.ffn_residual[index]
            x = apply(block.norm2, prefix + "norm2.", residual)
            x = block.activation(apply(block.linear1, prefix + "linear1.", x))
            hidden = residual + apply(block.linear2, prefix + "linear2.", x)
        else:
            hidden = apply(block, prefix, self.block_input[index], src_mask=self.mask, is_causal=True)
        for j in range(index+1, len(self.model.blocks)):
            hidden = apply(self.model.blocks[j], f"blocks.{j}.", hidden, src_mask=self.mask, is_causal=True)
        hidden = apply(self.model.norm, "norm.", hidden)
        return apply(self.model.output, "output.", hidden), f"{'ffn' if ffn else 'block'}-{index}"
