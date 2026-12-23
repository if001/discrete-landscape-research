"""Signals measured from ordinary forward passes on the fixed Transformer."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class ForwardSignal:
    loss: float
    token_loss: np.ndarray
    margin: np.ndarray
    rule_loss: tuple
    coverage_nll: float
    conditional_nll: float
    local: dict


def module_for(model, group):
    if group.endswith(".attention"):
        return model.get_submodule(group.removesuffix(".attention")+".self_attn")
    if group.endswith(".ffn"):
        return model.get_submodule(group.removesuffix(".ffn")+".linear2")
    return model.get_submodule(group)


@torch.no_grad()
def capture(model, batch, task, rule_mask, groups):
    outputs = {}
    callbacks = []
    def collect(name):
        def hook(_, args, value):
            value = value[0] if isinstance(value, tuple) else value
            outputs[name] = (args[0].detach(), value.detach())
        return hook
    try:
        for name in groups:
            callbacks.append(module_for(model, name).register_forward_hook(collect(name)))
        logits = model(batch[:,:-1])
    finally:
        for handle in callbacks:
            handle.remove()
    targets = batch[:,1:]
    token = F.cross_entropy(logits.flatten(0,1),targets.reshape(-1),reduction="none").view_as(targets)
    label_logits = logits.gather(-1, targets[...,None]).squeeze(-1)
    competitor = logits.clone()
    competitor.scatter_(-1, targets[...,None], -torch.inf)
    margin = label_logits - competitor.amax(-1)
    ordinary, rule = token[~rule_mask], token[rule_mask]
    split = tuple(float(p.mean()) if p.numel() else 0. for p in (ordinary,rule))
    mass, conditional = 0.,0.
    if rule.numel() and task in ("D3","D4"):
        lo,hi=(4,8) if task=="D3" else (0,8)
        scores=logits[rule_mask]
        group_partition=torch.logsumexp(scores[:,lo:hi],-1)
        mass=float((torch.logsumexp(scores,-1)-group_partition).mean())
        conditional=float(F.cross_entropy(scores[:,lo:hi],targets[rule_mask]-lo))
        if abs(mass+conditional-split[1])>1e-5:
            raise ValueError("Conditional loss decomposition disagrees with the reference NLL")
    return ForwardSignal(float(token.mean()), token.cpu().numpy(),margin.cpu().numpy(),split,mass,conditional,outputs)


def local_features(anchor, candidate, names):
    def rms(tensor):
        return float(tensor.square().mean().sqrt())
    energy = []
    input_shift = []
    for name in names:
        x, h = anchor.local[name]
        x2, h2 = candidate.local[name]
        energy.append(rms(h2-h)/max(rms(h),1e-6))
        # Embedding inputs are integer token IDs and remain unchanged in a weight intervention.
        input_shift.append(rms((x2-x).float())/max(rms(x.float()),1e-6))
    return np.asarray(energy), np.asarray(input_shift)


def scaled_gate(axis_groups, priorities):
    """Unit baseline plus a bounded positive gate on feature groups."""
    weights = np.asarray(priorities, dtype=np.float64)
    positive = weights[weights>0]
    if not len(positive):
        return np.ones(len(axis_groups))
    normalized = weights / max(float(np.median(positive)),1e-12)
    return 1. + np.clip(normalized[axis_groups],0.,2.)
