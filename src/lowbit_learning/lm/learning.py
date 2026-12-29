"""One optimizer or discrete state transition per effective batch."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from ..accounting import memory
from ..quantization import Codes, encode
from ..signals import update_signal
from ..state_transition import transition
from .model import Decoder


BOUNDS = (-8, 7)
METHODS = ("R0", "D-SR", "D-counter", "sign-group", "R1")


def calibrated(model):
    scales, centers = {}, {}
    for name, p in model.named_parameters():
        norm = p.ndim == 1 and name.endswith("weight")
        center = 1.0 if norm else 0.0
        scales[name] = (p.detach().abs().max().item() / 7 or 1/64) if p.ndim > 1 else (1/32 if norm else 1/64)
        if norm:
            centers[name] = center
    return scales, centers


class Learner:
    def __init__(self, specification, seed, method, rate, device):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.device = method, device
        torch.manual_seed(seed)
        model = Decoder(**specification)
        self.parameters = sum(p.numel() for p in model.parameters())
        self.scales, self.centers = calibrated(model)
        self.codes = self.model = self.optimizer = None
        self.continuous = method in ("R0", "R1")
        if self.continuous:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    scale, center = self.scales[name], self.centers.get(name, 0.)
                    q = encode(p, scale, center, BOUNDS)
                    p.copy_(q.float() * scale + center)
            self.model = model.to(device)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=rate, fused=device.type == "cuda")
        else:
            self.codes = Codes(model.to(device), self.scales, self.centers, BOUNDS, seed + 548000)
        self.initial = self._initial_distribution()

    @torch.no_grad()
    def _initial_distribution(self):
        codes = self.codes.q if self.codes is not None else {
            name: encode(p, self.scales[name], self.centers.get(name, 0.), BOUNDS)
            for name, p in self.model.named_parameters()
        }
        stats = []
        for q in codes.values():
            stats.append(torch.stack(((q == 0).float().mean(), ((q == -8) | (q == 7)).float().mean())))
        return {name: {"zero": float(z), "at_bounds": float(b)} for name, (z, b) in
                zip(codes, torch.stack(stats).cpu().tolist(), strict=True)}

    def logits(self, tokens, weights=None):
        if self.codes is not None:
            return self.codes.logits(tokens, weights)
        if self.method == "R1":
            params = {}
            for name, param in self.model.named_parameters():
                scale, center = self.scales[name], self.centers.get(name, 0.)
                q = encode(param, scale, center, BOUNDS)
                params[name] = q.float() * scale + center + (param - param.detach())
            return torch.func.functional_call(self.model, params, (tokens,))
        return self.model(tokens)

    @torch.no_grad()
    def discrete_step(self, weights, rate, diagnostic=False):
        mode = "sr" if self.method == "D-SR" else "counter"
        records, names = [], []
        for name, w in weights.items():
            source = w.grad
            scale = self.scales[name]
            q = self.codes.q[name]
            change = -rate * source / scale
            if self.method == "sign-group":
                change = update_signal(source, scale, rate, {"signal": "group"})
            c = None
            if mode == "counter":
                if name not in self.codes.counters:
                    self.codes.counters[name] = torch.zeros_like(q)
                c = self.codes.counters[name]
            after = transition(q, change, self.codes.rng, BOUNDS, mode, c)
            if diagnostic:
                moves = (after != q).float().mean()
                stats = (moves, ((after == -8) | (after == 7)).float().mean(), (source == 0).float().mean(),
                         change.abs().clamp_max(1).mean(), moves if c is not None else torch.zeros_like(moves))
                names.append(name)
                records.append(torch.stack(stats))
            self.codes.q[name] = after
            w.grad = None
        if not records:
            return {}
        keys = ("changed_fraction", "at_bounds_fraction", "zero_gradient_fraction",
                "mean_change_probability", "counter_pulse_fraction")
        return {name: dict(zip(keys, row, strict=True)) for name, row in
                zip(names, torch.stack(records).cpu().tolist(), strict=True)}

    def step(self, tokens, labels, valid, microbatch, rate, diagnostic=False):
        if valid < 1:
            raise ValueError("Update has no valid prediction tokens")
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            weights = dict(self.model.named_parameters())
        else:
            weights = self.codes.decode(gradients=True)
        summed = torch.zeros((), device=self.device)
        for x, y in zip(tokens.split(microbatch), labels.split(microbatch), strict=True):
            logits = self.logits(x.to(self.device), weights)
            raw_loss = F.cross_entropy(logits.flatten(0, 1), y.to(self.device).flatten(), reduction="sum")
            (raw_loss / valid).backward()
            summed += raw_loss.detach()
            del logits, raw_loss
        norms = torch.stack([torch.linalg.vector_norm(w.grad) for w in weights.values()])
        loss = float(summed / valid)
        if not math.isfinite(loss) or not bool(torch.isfinite(norms).all()):
            if self.optimizer is not None:
                self.optimizer.zero_grad(set_to_none=True)
            return None, {}
        if self.optimizer is not None:
            self.optimizer.param_groups[0]["lr"] = rate
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            if self.method == "R1":
                with torch.no_grad():
                    for name, p in weights.items():
                        center, scale = self.centers.get(name, 0.), self.scales[name]
                        p.clamp_(center + BOUNDS[0] * scale, center + BOUNDS[1] * scale)
            return loss, {}
        return loss, self.discrete_step(weights, rate, diagnostic)

    def state(self):
        if self.codes is not None:
            return self.codes.checkpoint()
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}

    def restore(self, state):
        if self.codes is not None:
            self.codes.restore(state)
        else:
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])

    def capacity(self):
        scales = np.array([*self.scales.values(), *self.centers.values()], dtype=np.float64)
        if self.codes is not None:
            return memory({"integer_codes": self.codes.q, "counter": self.codes.counters,
                           "scales_offsets": scales, "buffers": self.codes.buffers,
                           "rounding_rng": self.codes.rng.get_state()}, {"integer_codes": 4, "counter": 4})
        return memory({"weights": list(self.model.parameters()), "optimizer": self.optimizer.state_dict(),
                       "buffers": list(self.model.buffers()), "qat_scales_offsets": scales if self.method == "R1" else None})
