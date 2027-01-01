"""One optimizer or discrete state transition per effective batch."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from ..accounting import memory
from ..quantization import Codes, encode
from ..signal_state import MatrixSignal
from ..signals import update_signal
from ..state_transition import convert_counter_width, fine_residual_transition, narrow_fine_residual, residual_transition, transition
from ..strength import continuous_rms_delta, normalize_signal, rms_displacement
from .model import Decoder


BOUNDS = (-8, 7)
METHODS = ("R0", "D-SR", "D-counter", "sign-group", "R1", "SGD", "QAT-SGD", "D-counter-rms",
           "RMS-continuous", "RMS-QAT", "RMS-residual")
WEIGHT_DECAY = 0.01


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
    def __init__(self, specification, seed, method, rate, device, *, minimum_code_rms=None, counter_diagnostics=False, finer_matrix_grid=False,
                 matrix_pulse=None, matrix_signal=None, matrix_dynamics=None, matrix_residual=None):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.device = method, device
        self.rms_continuous = method in ("RMS-continuous", "RMS-QAT")
        self.residual = method == "RMS-residual"
        if method in ("D-counter-rms", "RMS-continuous", "RMS-QAT", "RMS-residual") and (
                minimum_code_rms is None or minimum_code_rms <= 0):
            raise ValueError("A positive code-space RMS floor is required")
        self.minimum_code_rms = minimum_code_rms
        self.counter_diagnostics = counter_diagnostics
        if matrix_pulse is not None and (not finer_matrix_grid or method != "D-counter-rms"):
            raise ValueError("Matrix pulse settings require fine-grid RMS D-counter")
        if matrix_signal is not None and matrix_pulse is None:
            raise ValueError("Matrix signal adaptation requires matrix pulse settings")
        self.signal_transform = MatrixSignal(matrix_signal) if matrix_signal is not None else None
        self.matrix_signal = matrix_signal
        if matrix_dynamics is not None and (
                matrix_dynamics not in ("continuous", "quantized-forward")
                or matrix_pulse is None or matrix_signal is not None):
            raise ValueError("Continuous matrix probes require unmodified P15 RMS")
        self.matrix_pulse = matrix_pulse
        if matrix_residual is not None and (matrix_residual not in ("Q-residual", "F32-residual")
                                           or matrix_pulse is None or matrix_dynamics or matrix_signal):
            raise ValueError("Fine residuals require the P15 matrix RMS rule")
        self.matrix_residual = matrix_residual
        self.matrix_dynamics = matrix_dynamics
        self.matrix_master = {}
        self.matrix_distance = {}
        self.audit = {}
        torch.manual_seed(seed)
        model = Decoder(**specification)
        self.parameters = sum(p.numel() for p in model.parameters())
        self.scales, self.centers = calibrated(model)
        self.tensor_bounds = {}
        self.initial_grid_errors = None
        if finer_matrix_grid:
            errors = [0.0, 0.0]
            elements = 0
            for name, p in model.named_parameters():
                if p.ndim == 2:
                    old_scale = self.scales[name]
                    self.scales[name] /= 16
                    self.tensor_bounds[name] = (-128, 112)
                    for i, (scale, bounds) in enumerate(((old_scale, BOUNDS),
                            (self.scales[name], self.tensor_bounds[name]))):
                        q = encode(p, scale, 0., bounds)
                        errors[i] += float((q.float() * scale - p.detach()).square().sum())
                    elements += p.numel()
            self.initial_grid_errors = {key: math.sqrt(value / elements) for key, value in
                                        zip(("fixed_int4_rmse", "finer_int8_rmse"), errors, strict=True)}
        self.codes = self.model = self.optimizer = None
        self.sgd = method in ("SGD", "QAT-SGD")
        self.qat = method in ("R1", "QAT-SGD", "RMS-QAT")
        self.continuous = self.rms_continuous or method in ("R0", "R1", "SGD", "QAT-SGD")
        if self.continuous:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    scale, center = self.scales[name], self.centers.get(name, 0.)
                    q = encode(p, scale, center, self.tensor_bounds.get(name, BOUNDS))
                    p.copy_(q.float() * scale + center)
            self.model = model.to(device)
            if self.sgd:
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=rate, momentum=0)
            elif not self.rms_continuous:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=rate, weight_decay=WEIGHT_DECAY,
                                                   fused=device.type == "cuda")
        else:
            self.codes = Codes(model.to(device), self.scales, self.centers, BOUNDS, seed + 548000,
                               tensor_bounds=self.tensor_bounds)
        self.initial = self._initial_distribution()
        if self.matrix_dynamics:
            initial = self.codes.decode()
            for name in self.tensor_bounds:
                self.matrix_master[name] = initial[name]
                del self.codes.q[name]

    @torch.no_grad()
    def _initial_distribution(self):
        codes = self.codes.q if self.codes is not None else {
            name: encode(p, self.scales[name], self.centers.get(name, 0.), self.tensor_bounds.get(name, BOUNDS))
            for name, p in self.model.named_parameters()
        }
        stats = []
        for name, q in codes.items():
            low, high = self.tensor_bounds.get(name, BOUNDS)
            stats.append(torch.stack(((q == 0).float().mean(), ((q == low) | (q == high)).float().mean())))
        return {name: {"zero": float(z), "at_bounds": float(b)} for name, (z, b) in
                zip(codes, torch.stack(stats).cpu().tolist(), strict=True)}

    def logits(self, tokens, weights=None, *, position_offset=0):
        options = {"position_offset": position_offset} if position_offset else {}
        if self.codes is not None:
            if self.matrix_dynamics:
                weights = self.discrete_weights(gradients=False) if weights is None else weights
                if self.matrix_dynamics == "quantized-forward":
                    weights = dict(weights)
                    for name in self.matrix_master:
                        source = weights[name]
                        center, scale = self.centers.get(name, 0.), self.scales[name]
                        q = encode(source, scale, center, self.tensor_bounds[name])
                        weights[name] = q.float() * scale + center + (source - source.detach())
            return self.codes.logits(tokens, weights, **options)
        if self.qat:
            params = {}
            for name, param in self.model.named_parameters():
                scale, center = self.scales[name], self.centers.get(name, 0.)
                q = encode(param, scale, center, self.tensor_bounds.get(name, BOUNDS))
                params[name] = q.float() * scale + center + (param - param.detach())
            return torch.func.functional_call(self.model, params, (tokens,), options)
        return self.model(tokens, **options)

    def discrete_weights(self, *, gradients):
        weights = self.codes.decode(gradients=gradients)
        if self.matrix_dynamics:
            weights.update({name: master.detach().requires_grad_(gradients)
                            for name, master in self.matrix_master.items()})
            return {name: weights[name] for name in self.codes.layout}
        return weights

    @torch.no_grad()
    def matrix_probe_step(self, name, source, rate, diagnostic):
        master = self.matrix_master[name]
        scale, center = self.scales[name], self.centers.get(name, 0.)
        low, high = self.tensor_bounds[name]
        change, rms = rms_displacement(source, scale * self.matrix_pulse["signal_scale_multiplier"],
                                       rate, self.matrix_pulse["epsilon"])
        displacement = change.clamp(-1, 1) * (scale * self.matrix_pulse["width"] / 4)
        proposed = master + displacement
        bounded = proposed.clamp(center + low * scale, center + high * scale)
        actual = bounded - master
        sums = torch.stack((actual.abs().sum(), actual.square().sum())).double()
        if name not in self.matrix_distance:
            self.matrix_distance[name] = torch.zeros_like(sums)
        self.matrix_distance[name].add_(sums)
        master.copy_(bounded)
        # Keep subsequent vector draws in the same RNG positions as the integer comparison.
        torch.rand(source.shape, generator=self.codes.rng, device=self.device)
        if not diagnostic:
            return {}
        return dict(zip(("code_gradient_rms", "probability_clip_fraction", "boundary_clip_fraction",
                         "real_mean_absolute_change", "real_change_rms",
                         "cumulative_real_l1", "cumulative_real_squared"),
                        torch.stack((rms, (change.abs() > 1).float().mean(), (proposed != bounded).float().mean(),
                                     actual.abs().mean(), actual.square().mean().sqrt(),
                                     *self.matrix_distance[name])).cpu().tolist(), strict=True))

    @torch.no_grad()
    def discrete_step(self, weights, rate, diagnostic=False):
        mode = "sr" if self.method == "D-SR" else "counter"
        records, names, extended = [], [], {}
        signal_samples, probe_metrics, residual_boundary = {}, {}, {}
        for name, w in weights.items():
            source = w.grad
            scale = self.scales[name]
            if name in self.matrix_master:
                if diagnostic:
                    probe_metrics[name] = self.matrix_probe_step(name, source, rate, True)
                else:
                    self.matrix_probe_step(name, source, rate, False)
                w.grad = None
                continue
            q = self.codes.q[name]
            fine_residual = self.matrix_residual if name in self.tensor_bounds else None
            bounds = self.tensor_bounds.get(name, BOUNDS)
            signal_stats = {}
            rms = None
            width = 1
            if self.method == "sign-group":
                change = update_signal(source, scale, rate, {"signal": "group"})
            elif self.method == "D-counter-rms" or self.residual:
                floor, strength = self.minimum_code_rms, rate
                if self.tensor_bounds:
                    if name in self.tensor_bounds:
                        floor *= 16
                    else:
                        strength = 0.05
                signal_scale = scale
                if self.matrix_pulse is not None and name in self.tensor_bounds:
                    signal_scale *= self.matrix_pulse["signal_scale_multiplier"]
                    floor = self.matrix_pulse["epsilon"]
                    width = self.matrix_pulse["width"]
                if self.signal_transform is not None and name in self.tensor_bounds:
                    raw = -source / signal_scale
                    if diagnostic:
                        signal_stats["raw_code_gradient_rms"] = torch.linalg.vector_norm(raw) / math.sqrt(raw.numel())
                    transformed, stats = self.signal_transform.transform(name, raw, diagnostic)
                    signal_stats.update(stats)
                    change, rms = normalize_signal(transformed, strength, floor)
                    del raw, transformed
                else:
                    change, rms = rms_displacement(source, signal_scale, strength, floor)
            else:
                change = -rate * source / scale
            c = None
            if mode == "counter":
                if name not in self.codes.counters:
                    self.codes.counters[name] = torch.zeros_like(q, dtype=torch.float32 if self.residual or fine_residual == "F32-residual" else q.dtype)
                c = self.codes.counters[name]
            observation = {} if diagnostic and self.counter_diagnostics and c is not None else None
            if fine_residual:
                after = fine_residual_transition(q, change, self.codes.rng, bounds, c, width, fine_residual,
                                                 observations=observation)
                if observation is not None:
                    residual_boundary[name] = observation.pop("boundary_evidence_units")
            elif self.residual:
                after = residual_transition(q, change, bounds, c, observations=observation)
            else:
                after = transition(q, change, self.codes.rng, bounds, mode, c, observations=observation, width=width,
                                   measure_clamp=self.matrix_pulse is not None)
            if self.counter_diagnostics:
                moved = (after != q).count_nonzero()
                if name not in self.audit:
                    sample = q.flatten()[::max(1, math.ceil(q.numel() / 128))].clone()
                    self.audit[name] = {"initial": sample, "ever_changed": torch.zeros_like(sample, dtype=torch.bool),
                                        "total_moves": moved.new_zeros(())}
                audit = self.audit[name]
                audit["total_moves"].add_(moved)
                if self.matrix_pulse is not None:
                    distance = (after.to(torch.int16) - q).abs()
                    if "total_code_distance" not in audit:
                        audit["total_code_distance"] = moved.new_zeros(())
                        audit["total_squared_code_distance"] = moved.new_zeros(())
                    distance_sum = distance.sum()
                    squared_sum = distance.to(torch.int32).square().sum()
                    audit["total_code_distance"].add_(distance_sum)
                    audit["total_squared_code_distance"].add_(squared_sum)
                stride = max(1, math.ceil(q.numel() / 128))
                sample_pulse = after.flatten()[::stride] != q.flatten()[::stride]
                audit["ever_changed"].logical_or_(sample_pulse)
                if self.residual:
                    if "wait_age" not in audit:
                        audit["wait_age"] = torch.zeros_like(sample_pulse, dtype=torch.int64)
                        audit["wait_sum"] = moved.new_zeros(())
                        audit["wait_count"] = moved.new_zeros(())
                    audit["wait_age"].add_(1)
                    audit["wait_sum"].add_((audit["wait_age"] * sample_pulse).sum())
                    audit["wait_count"].add_(sample_pulse.count_nonzero())
                    audit["wait_age"].masked_fill_(sample_pulse, 0)
                if observation is not None:
                    sample = change.flatten()[::stride].abs().clamp_max(1)
                    probabilities = torch.quantile(sample, sample.new_tensor([0.1, 0.5, 0.9]))
                    if fine_residual:
                        units = c.float() / (16 if fine_residual == "Q-residual" else 1)
                        counts = units.histc(bins=7, min=-4, max=4)
                    elif self.residual:
                        counts = c.float().histc(bins=7, min=-4, max=4)
                    elif torch.are_deterministic_algorithms_enabled():
                        counts = torch.stack([(c == value).count_nonzero() for value in range(-3, 4)])
                    else:
                        counts = c.float().histc(bins=7, min=-3, max=3)
                    net = (after.flatten()[::stride].float() - audit["initial"].float()).abs().mean()
                    input_rms = rms if rms is not None else torch.linalg.vector_norm(source) / (scale * math.sqrt(source.numel()))
                    scalars = (*observation.values(), moved, audit["total_moves"],
                               net, (~audit["ever_changed"]).float().mean(), input_rms)
                    if self.matrix_pulse is not None:
                        scalars += (distance_sum, squared_sum, audit["total_code_distance"],
                                    audit["total_squared_code_distance"],
                                    ((after.to(torch.int16) - q) % width != 0).count_nonzero(),
                                    (after == 0).count_nonzero())
                    if self.residual:
                        scalars += (audit["wait_count"], audit["wait_sum"], audit["wait_age"].double().mean())
                    metrics = torch.cat((torch.stack([value.double() for value in scalars]),
                                         probabilities, counts))
                    extended[name] = (q.numel(), metrics)
            if diagnostic:
                if signal_stats:
                    signal_stats.update(positive_update_fraction=(after > q).float().mean(),
                                        negative_update_fraction=(after < q).float().mean())
                    signal_samples[name] = signal_stats
                moves = (after != q).float().mean()
                stats = (moves, ((after == bounds[0]) | (after == bounds[1])).float().mean(), (source == 0).float().mean(),
                         change.abs().clamp_max(1).mean(), moves if c is not None else torch.zeros_like(moves),
                         (change.abs() > 1).float().mean(), change.square().mean().sqrt(),
                         source.square().mean().sqrt(),
                         ((change != 0) & (change.abs() < .01)).float().mean(),
                         (after.to(torch.int16) - q).abs().float().mean() * scale)
                names.append(name)
                records.append(torch.stack(stats))
            self.codes.q[name] = after
            w.grad = None
        if not records:
            return {}
        keys = ("changed_fraction", "at_bounds_fraction", "zero_gradient_fraction",
                "mean_change_probability", "counter_pulse_fraction", "probability_clip_fraction",
                "displacement_rms", "gradient_rms", "weak_signal_fraction", "real_mean_absolute_change")
        result = {name: dict(zip(keys, row, strict=True)) for name, row in
                  zip(names, torch.stack(records).cpu().tolist(), strict=True)}
        if extended:
            keys = ("evidence_count", "cancelled_count", "threshold_count", "boundary_discard_count")
            if self.matrix_pulse is not None:
                keys += ("pulse_clamp_count",)
            keys += ("moved_count", "cumulative_moved_count", "sample_mean_absolute_net_code_change",
                    "sample_unchanged_fraction", "code_gradient_rms")
            if self.matrix_pulse is not None:
                keys += ("code_distance", "squared_code_distance", "cumulative_code_distance",
                         "cumulative_squared_code_distance", "residue_switch_count", "zero_count")
            if self.residual:
                keys += ("sample_completed_waits", "sample_completed_wait_steps", "sample_pending_wait_mean")
            keys += ("sample_p10", "sample_p50", "sample_p90")
            values = torch.stack([row[1] for row in extended.values()]).cpu().tolist()
            for (name, (count, _)), row in zip(extended.items(), values, strict=True):
                result[name].update(zip(keys, row[:-7], strict=True))
                result[name].update(elements=count, counter_histogram=row[-7:])
                if self.matrix_pulse is not None:
                    scale = self.scales[name]
                    result[name]["real_change_rms"] = math.sqrt(result[name]["squared_code_distance"] / count) * scale
        if signal_samples:
            # A mode uses the same fields for every sampled matrix.
            keys = tuple(next(iter(signal_samples.values())))
            values = torch.stack([torch.stack([row[key].float() for key in keys])
                                  for row in signal_samples.values()]).cpu().tolist()
            for name, row in zip(signal_samples, values, strict=True):
                result[name].update(zip(keys, row, strict=True))
        if residual_boundary:
            for name, units in zip(residual_boundary, torch.stack(list(residual_boundary.values())).cpu().tolist(), strict=True):
                result[name]["boundary_evidence_units"] = units
        return result | probe_metrics

    @torch.no_grad()
    def switch_matrix_pulse(self, new_width, *, reset=False):
        old_width = self.matrix_pulse["width"]
        measurements = {}
        for name, bounds in self.tensor_bounds.items():
            before = self.codes.q[name]
            first_counter = self.codes.counters[name]
            if reset:
                after, counter = before, torch.zeros_like(first_counter)
                lost = old_width * first_counter.to(torch.int16)
                clamped = torch.zeros_like(before, dtype=torch.bool)
            elif self.matrix_residual:
                factor = 16 if self.matrix_residual == "Q-residual" else 1
                after, counter, lost, clamped = narrow_fine_residual(before, first_counter, bounds, old_width, new_width, factor)
                lost = lost / factor
            else:
                after, counter, lost, clamped = convert_counter_width(before, first_counter, bounds, old_width, new_width)
            code_change = (after.to(torch.int16) - before).to(torch.int32)
            scale = self.scales[name]
            measurements[name] = {
                "elements": before.numel(),
                "changed_count": int(code_change.count_nonzero()),
                "changed_class_mod_old_width": int((code_change % old_width).count_nonzero()),
                "clamped_count": int(clamped.count_nonzero()),
                "real_l1": float(code_change.abs().sum()) * scale,
                "real_squared_sum": float(code_change.square().sum()) * scale**2,
                "lost_evidence_in_new_units": float(lost.abs().sum()) / new_width,
                "signed_lost_evidence_in_new_units": float(lost.sum()) / new_width,
                "evidence_discard_count": int(lost.count_nonzero()),
            }
            self.codes.q[name], self.codes.counters[name] = after, counter
        self.matrix_pulse = self.matrix_pulse | {"width": new_width}
        return measurements

    def step(self, tokens, labels, valid, microbatch, rate, diagnostic=False):
        if valid < 1:
            raise ValueError("Update has no valid prediction tokens")
        if self.continuous:
            self.model.zero_grad(set_to_none=True)
            weights = dict(self.model.named_parameters())
        else:
            weights = self.discrete_weights(gradients=True)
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
        if self.rms_continuous:
            return loss, self.continuous_rms_step(weights, rate, diagnostic)
        if self.optimizer is not None:
            self.optimizer.param_groups[0]["lr"] = rate
            metrics = self.sgd_decay(weights, rate, diagnostic) if self.sgd else {}
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            if self.qat:
                with torch.no_grad():
                    for name, p in weights.items():
                        center, scale = self.centers.get(name, 0.), self.scales[name]
                        low, high = self.tensor_bounds.get(name, BOUNDS)
                        p.clamp_(center + low * scale, center + high * scale)
            return loss, metrics
        return loss, self.discrete_step(weights, rate, diagnostic)

    @torch.no_grad()
    def continuous_rms_step(self, weights, rate, diagnostic):
        records = []
        for name, p in weights.items():
            scale, center = self.scales[name], self.centers.get(name, 0.)
            delta, rms = continuous_rms_delta(p.grad, scale, rate, self.minimum_code_rms)
            before = p.clone() if diagnostic else None
            p.add_(delta)
            if self.qat:
                low, high = self.tensor_bounds.get(name, BOUNDS)
                p.clamp_(center + low * scale, center + high * scale)
            if diagnostic:
                applied = p - before
                records.append(torch.stack((rms, applied.abs().mean(), applied.square().mean().sqrt())))
            p.grad = None
        if not records:
            return {}
        return {name: {"code_gradient_rms": r, "applied_real_mean_absolute": a, "applied_real_rms": v}
                for name, (r, a, v) in zip(weights, torch.stack(records).cpu().tolist(), strict=True)}

    @torch.no_grad()
    def sgd_decay(self, weights, rate, diagnostic):
        records = []
        for p in weights.values():
            before = p.clone() if diagnostic else None
            p.mul_(1. - rate * WEIGHT_DECAY)
            if diagnostic:
                records.append(torch.stack(((p - before).square().mean().sqrt(),
                                            p.grad.square().mean().sqrt() * rate)))
        if not records:
            return {}
        return {name: {"applied_decay_rms": decay, "sgd_gradient_update_rms": update}
                for name, (decay, update) in zip(weights, torch.stack(records).cpu().tolist(), strict=True)}

    def state(self):
        if self.codes is not None:
            result = self.codes.checkpoint()
            if self.counter_diagnostics:
                result["audit"] = self.audit
            if self.matrix_pulse is not None:
                result["matrix_pulse"] = self.matrix_pulse
                result["scales"] = self.scales
            if self.matrix_residual:
                result["matrix_residual"] = self.matrix_residual
            if self.matrix_dynamics:
                result["matrix_dynamics"] = self.matrix_dynamics
                result["matrix_master"] = self.matrix_master
                result["matrix_distance"] = self.matrix_distance
            if self.signal_transform is not None:
                result["matrix_signal"] = self.matrix_signal
                result["signal_history"] = self.signal_transform.history
            return result
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict() if self.optimizer else None}

    def restore(self, state):
        if self.codes is not None:
            if self.matrix_pulse is not None and (
                    state["matrix_pulse"] != self.matrix_pulse or state["scales"] != self.scales):
                raise ValueError("Matrix pulse settings or scales differ from the checkpoint")
            if self.matrix_residual and state["matrix_residual"] != self.matrix_residual:
                raise ValueError("Matrix residual differs from checkpoint")
            self.codes.restore(state)
            if self.matrix_dynamics:
                if state["matrix_dynamics"] != self.matrix_dynamics:
                    raise ValueError("Continuous probe mode differs from checkpoint")
                self.matrix_master = {name: value.to(self.device, copy=True) for name, value in state["matrix_master"].items()}
                self.matrix_distance = {name: value.to(self.device, copy=True) for name, value in state["matrix_distance"].items()}
            if self.signal_transform is not None:
                if state["matrix_signal"] != self.matrix_signal:
                    raise ValueError("Signal settings differ from the checkpoint")
                self.signal_transform.history = {name: tuple(value.to(self.device, copy=True) for value in row)
                                                 for name, row in state["signal_history"].items()}
            if self.counter_diagnostics:
                self.audit = {name: {key: value.to(self.device) for key, value in entry.items()}
                              for name, entry in state["audit"].items()}
        else:
            self.model.load_state_dict(state["model"])
            if self.optimizer is not None:
                self.optimizer.load_state_dict(state["optimizer"])

    def capacity(self):
        scales = np.array([*self.scales.values(), *self.centers.values()], dtype=np.float64)
        if self.codes is not None:
            result = memory({"integer_codes": self.codes.q, "counter": self.codes.counters,
                           "scales_offsets": scales, "buffers": self.codes.buffers,
                           "rounding_rng": self.codes.rng.get_state()}, {"integer_codes": 4, "counter": 32 if self.residual else 4})
            result["integer_codes"]["logical_bits"] += 4 * sum(
                self.codes.q[name].numel() for name in self.tensor_bounds if name in self.codes.q)
            if self.matrix_residual:
                bits = 32 if self.matrix_residual == "F32-residual" else 7
                result["counter"]["logical_bits"] += (bits - 4) * sum(
                    self.codes.counters[name].numel() for name in self.tensor_bounds if name in self.codes.counters)
            if self.matrix_dynamics:
                result.update(memory({"matrix_master": self.matrix_master}))
            if self.signal_transform is not None:
                result.update(memory({"matrix_history": self.signal_transform.history}))
            return result
        return memory({"weights": list(self.model.parameters()), "optimizer": self.optimizer.state_dict() if self.optimizer else None,
                       "buffers": list(self.model.buffers()), "qat_scales_offsets": scales if self.qat else None,
                       "rms_scales_offsets": scales if self.rms_continuous and not self.qat else None})
