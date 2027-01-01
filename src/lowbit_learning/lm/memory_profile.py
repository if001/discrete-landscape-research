"""Measure coexisting CUDA storages and replay final-microbatch gradient release."""

import math
from contextlib import ExitStack, nullcontext

import torch
from torch.nn import functional as F

from ..accounting import tensors
from .learning import Learner


def storages(item):
    result = {}
    for tensor in tensors(item):
        if torch.is_tensor(tensor) and tensor.is_cuda:
            storage = tensor.untyped_storage()
            result[storage.data_ptr()] = storage.nbytes()
    return result


class SavedTensor:
    def __init__(self, tensor, live):
        self.tensor = tensor.detach()
        self.live = live
        self.storage = storages(tensor)
        for ptr, size in self.storage.items():
            _, count = live.get(ptr, (size, 0))
            live[ptr] = (size, count + 1)

    def __del__(self):
        for ptr, size in self.storage.items():
            _, count = self.live[ptr]
            if count == 1:
                del self.live[ptr]
            else:
                self.live[ptr] = (size, count - 1)


class ProfiledLearner(Learner):
    def __init__(self, *args, profiling_mode, samples, **kwargs):
        super().__init__(*args, **kwargs)
        self.profiling_mode = profiling_mode
        self.samples = set(samples)
        self.iteration = 0
        self.trace = []
        self.gradient_trace = {}
        self.stream_rng = {}
        if profiling_mode in ("paired", "stream"):
            if self.method != "D-counter-rms" or self.signal_transform or self.matrix_dynamics:
                raise ValueError("The gradient release prototype is limited to ordinary P15")
            seed = self.codes.rng.initial_seed()
            self.stream_rng = {name: torch.Generator(device=self.device).manual_seed(seed + 170000 + i)
                               for i, name in enumerate(self.codes.layout)}

    def state(self):
        state = super().state()
        state["profile_iteration"] = self.iteration
        if self.stream_rng:
            state["profile_rng"] = {name: rng.get_state() for name, rng in self.stream_rng.items()}
        return state

    def restore(self, state):
        super().restore(state)
        self.iteration = state["profile_iteration"]
        for name, rng in self.stream_rng.items():
            rng.set_state(state["profile_rng"][name].cpu())

    def capacity(self):
        capacity = super().capacity()
        if self.stream_rng:
            nbytes = sum(rng.get_state().numel() for rng in self.stream_rng.values())
            capacity["profile_rng"] = {"actual_bytes": nbytes, "logical_bits": nbytes * 8}
        return capacity

    def snapshot(self, label, weights, live):
        torch.cuda.synchronize(self.device)
        cuda = torch.cuda
        if self.codes is None:
            persistent = [list(self.model.parameters()), list(self.model.buffers()), self.optimizer.state_dict()]
        else:
            persistent = [self.codes.q, self.codes.counters, self.codes.buffers]
        categories = {
            "persistent_gpu": storages(persistent),
            "decoded_fp32": storages(weights) if self.codes is not None else {},
            "gradients": storages([w.grad for w in weights.values()]),
            **self.additional_storages(),
            "saved_for_backward": {ptr: size for ptr, (size, _) in live.items()},
        }
        counts, seen = {}, set()
        for name, group in categories.items():
            counts[name] = sum(size for ptr, size in group.items() if ptr not in seen)
            seen.update(group)
        allocated, reserved = cuda.memory_allocated(self.device), cuda.memory_reserved(self.device)
        counts["other_allocated"] = allocated - sum(counts.values())
        self.trace.append({
            "step": self.iteration, "point": label, "bytes": counts, "allocated": allocated, "reserved": reserved,
            "preceding_interval_peak_allocated": cuda.max_memory_allocated(self.device),
            "preceding_interval_peak_reserved": cuda.max_memory_reserved(self.device),
        })
        cuda.reset_peak_memory_stats(self.device)

    def additional_storages(self):
        return {}

    def param_step(self, name, weight, rate, diagnostic):
        generator = self.codes.rng
        self.codes.rng = self.stream_rng[name]
        try:
            return self.discrete_step({name: weight}, rate, diagnostic)
        finally:
            self.codes.rng = generator

    def step(self, tokens, labels, valid, microbatch, rate, diagnostic=False):
        if valid < 1:
            raise ValueError("Update has no valid prediction tokens")
        self.iteration += 1
        observed = self.iteration in self.samples
        live = {}
        if observed:
            self.snapshot("before decode", {}, live)
        if self.continuous:
            self.model.zero_grad(set_to_none=True)
            weights = dict(self.model.named_parameters())
        else:
            weights = self.discrete_weights(gradients=True)
        if observed:
            self.snapshot("weights ready", weights, live)
        summed = torch.zeros((), device=self.device)
        records, seen, finite, grad_sample = {}, set(), [], {}

        def update(name, w):
            if name in seen:
                raise RuntimeError(f"More than one final accumulation for {name}")
            seen.add(name)
            finite.append(torch.linalg.vector_norm(w.grad))
            if observed:
                flat = w.grad.flatten()
                grad_sample[name] = flat[::max(1, math.ceil(flat.numel() / 16))].clone()
            records.update(self.param_step(name, w, rate, diagnostic))

        inputs, targets = tokens.split(microbatch), labels.split(microbatch)
        with ExitStack() as handles:
            for i, (x, y) in enumerate(zip(inputs, targets, strict=True)):
                if self.profiling_mode == "stream" and i == len(inputs) - 1:
                    for name, weight in weights.items():
                        handle = weight.register_post_accumulate_grad_hook(lambda w, key=name: update(key, w))
                        handles.callback(handle.remove)
                capture = torch.autograd.graph.saved_tensors_hooks(lambda t: SavedTensor(t, live),
                    lambda saved: saved.tensor) if observed else nullcontext()
                with capture:
                    logits = self.logits(x.to(self.device), weights)
                    loss = F.cross_entropy(logits.flatten(0, 1), y.to(self.device).flatten(), reduction="sum")
                    average = loss / valid
                if observed:
                    self.snapshot(f"microbatch {i + 1} forward", weights, live)
                average.backward()
                summed += loss.detach()
                del logits, loss, average
                if observed:
                    self.snapshot(f"microbatch {i + 1} backward", weights, live)
        if self.profiling_mode == "stream" and seen != weights.keys():
            raise RuntimeError("An effective-batch gradient did not complete")
        norms = finite if self.profiling_mode == "stream" else [torch.linalg.vector_norm(w.grad) for w in weights.values()]
        average_loss = float(summed / valid)
        if not math.isfinite(average_loss) or not bool(torch.isfinite(torch.stack(norms)).all()):
            return None, {}
        if observed:
            self.snapshot("before batch update", weights, live)
        if self.optimizer is not None:
            self.optimizer.param_groups[0]["lr"] = rate
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        elif self.profiling_mode == "paired":
            for name, w in weights.items():
                if observed:
                    flat = w.grad.flatten()
                    grad_sample[name] = flat[::max(1, math.ceil(flat.numel() / 16))].clone()
                records.update(self.param_step(name, w, rate, diagnostic))
        elif self.profiling_mode == "profile":
            records = self.discrete_step(weights, rate, diagnostic)
        if observed:
            self.snapshot("after batch update", weights, live)
            if grad_sample:
                self.gradient_trace[self.iteration] = {name: values.cpu().tolist() for name, values in grad_sample.items()}
        return average_loss, records
