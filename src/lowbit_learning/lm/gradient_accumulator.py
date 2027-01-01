"""Keep only a reduced-precision sum between FP32 backward passes."""

import math
from contextlib import ExitStack, nullcontext

import torch
from torch.nn import functional as F

from ..strength import rms_displacement
from .memory_profile import ProfiledLearner, SavedTensor, storages


class AccumulatingLearner(ProfiledLearner):
    def __init__(self, *args, accumulation_dtype, **kwargs):
        super().__init__(*args, profiling_mode="stream", **kwargs)
        if accumulation_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Unsupported gradient accumulation storage")
        self.accumulation_dtype = accumulation_dtype
        self.accumulators = {}
        self.sample_error = {}

    def additional_storages(self):
        return {"gradient_accumulators": storages(self.accumulators)}

    def step(self, tokens, labels, valid, microbatch, rate, diagnostic=False):
        if valid < 1:
            raise ValueError("Update has no valid prediction tokens")
        if self.accumulators:
            raise RuntimeError("A previous effective batch has unconsumed gradients")
        self.iteration += 1
        observed = self.iteration in self.samples
        live = {}
        if observed:
            self.snapshot("before decode", {}, live)
        weights = self.discrete_weights(gradients=True)
        if observed:
            self.snapshot("weights ready", weights, live)
        records, seen, norms = {}, set(), []
        expected, actual, comparison_gradients = {}, {}, {}
        summed = torch.zeros((), device=self.device)
        inputs, targets = tokens.split(microbatch), labels.split(microbatch)

        @torch.no_grad()
        def collect(name, w):
            if name in seen or w.grad is None or w.grad.dtype != torch.float32:
                raise RuntimeError(f"Invalid post-accumulation gradient for {name}")
            seen.add(name)
            gradient = w.grad
            if observed:
                sample = gradient.flatten()[::max(1, math.ceil(gradient.numel() / 512))]
                if name in expected:
                    expected[name].add_(sample)
                else:
                    expected[name] = sample.clone()
            previous = self.accumulators.pop(name, None)
            if previous is not None:
                gradient = previous.float().add_(gradient)
                del previous
            w.grad = None
            if final:
                if observed:
                    sample = gradient.flatten()[::max(1, math.ceil(gradient.numel() / 512))]
                    actual[name] = sample.clone()
                    flat = gradient.flatten()
                    comparison_gradients[name] = flat[::max(1, math.ceil(flat.numel() / 16))].clone()
                norms.append(torch.linalg.vector_norm(gradient))
                w.grad = gradient
                records.update(self.param_step(name, w, rate, diagnostic))
            else:
                self.accumulators[name] = gradient.to(self.accumulation_dtype)

        try:
            with ExitStack() as handles:
                for name, weight in weights.items():
                    hook = weight.register_post_accumulate_grad_hook(lambda w, key=name: collect(key, w))
                    handles.callback(hook.remove)
                for i, (x, y) in enumerate(zip(inputs, targets, strict=True)):
                    final = i == len(inputs) - 1
                    seen.clear()
                    capture = torch.autograd.graph.saved_tensors_hooks(
                        lambda t: SavedTensor(t, live), lambda saved: saved.tensor) if observed else nullcontext()
                    with capture:
                        logits = self.logits(x.to(self.device), weights)
                        loss = F.cross_entropy(logits.flatten(0, 1), y.to(self.device).flatten(), reduction="sum")
                        scaled = loss / valid
                    if observed:
                        self.snapshot(f"microbatch {i + 1} forward", weights, live)
                    scaled.backward()
                    if seen != weights.keys():
                        raise RuntimeError("An effective-batch gradient did not complete")
                    summed += loss.detach()
                    del logits, loss, scaled
                    if observed:
                        self.snapshot(f"microbatch {i + 1} backward", weights, live)
        finally:
            self.accumulators.clear()
        average_loss = float(summed / valid)
        if not math.isfinite(average_loss) or not bool(torch.isfinite(torch.stack(norms)).all()):
            return None, {}
        records.update(self.finish_effective_update(rate, diagnostic))
        if observed:
            self.snapshot("after batch update", weights, live)
            self.gradient_trace[self.iteration] = {name: values.cpu().tolist()
                                                   for name, values in comparison_gradients.items()}
            self.sample_error[self.iteration] = {
                name: gradient_error(x, actual[name], *self.signal_settings(name, rate))
                for name, x in expected.items()}
        return average_loss, records


    def finish_effective_update(self, rate, diagnostic):
        return {}

    def signal_settings(self, name, rate):
        if name in self.tensor_bounds:
            return (self.scales[name] * self.matrix_pulse["signal_scale_multiplier"],
                    rate, self.matrix_pulse["epsilon"])
        return self.scales[name], .05, self.minimum_code_rms


@torch.no_grad()
def gradient_error(reference, actual, scale, strength, floor):
    reference_signal, _ = rms_displacement(reference, scale, strength, floor)
    actual_signal, _ = rms_displacement(actual, scale, strength, floor)
    signal_difference = (actual_signal.clamp(-1, 1) - reference_signal.clamp(-1, 1)).abs()
    x, y = reference.double(), actual.double()
    values = torch.stack(((x-y).norm(), x.norm(), y.norm(), torch.dot(x, y),
                          ((x != 0) & (x.sign() == y.sign())).count_nonzero(),
                          x.count_nonzero(), ((x != 0) & (y == 0)).count_nonzero(),
                          signal_difference.mean(), signal_difference.max(),
                          ((reference_signal.abs() > 1) != (actual_signal.abs() > 1)).double().mean()))
    error, a, b, dot, sign, n, lost, signal_mae, signal_max, clip = values.cpu().tolist()
    return {"relative_l2": error / a if a else None,
            "cosine": min(1., max(-1., dot / (a * b))) if a and b else None,
            "sign_agreement": sign / n if n else None,
            "reference_nonzero": int(n), "nonzero_rounded_to_zero": int(lost),
            "reference_l2": a, "actual_l2": b, "dot": dot,
            "sample_rms_relative_delta": (b - a) / a if a else None,
            "sample_rms_signal_mae": signal_mae, "sample_rms_signal_max_abs_difference": signal_max,
            "sample_rms_signal_clip_disagreement": clip}
