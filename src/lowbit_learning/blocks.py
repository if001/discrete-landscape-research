"""Local operations on the fixed decoder's authoritative integer state."""

import torch
from torch.func import functional_call
from torch.nn import functional as F


def embedding(codes, tokens, params):
    return F.embedding(tokens, params["weight"]) + codes.buffers["positions"][:tokens.shape[1]]


def block(codes, index, hidden, params):
    length = hidden.shape[1]
    mask = codes.buffers["causal"][:length, :length]
    return functional_call(codes.model.blocks[index], params, (hidden,),
                           {"src_mask": mask, "is_causal": True})


def normalized(hidden, module, params):
    return functional_call(module, params, (hidden,))


def head(codes, hidden, norm, output):
    return F.linear(normalized(hidden, codes.model.norm, norm), output["weight"], output["bias"])


@torch.no_grad()
def trace(codes, tokens):
    states = [embedding(codes, tokens, codes.decode("embedding."))]
    for index in range(len(codes.model.blocks)):
        states.append(block(codes, index, states[-1], codes.decode(f"blocks.{index}.")))
    return states, head(codes, states[-1], codes.decode("norm."), codes.decode("output."))


def residual(logits, labels):
    return logits.softmax(dim=-1) - F.one_hot(labels, logits.shape[-1])


def local_grad(objective, params):
    return dict(zip(params, torch.autograd.grad(objective, tuple(params.values())), strict=True))


def flat(activation):
    return activation.flatten(0, 1)
