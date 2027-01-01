"""Evaluate and checkpoint the shared natural-language training loop."""

import json
import math
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
from torch.nn import functional as F

from .compute_accounting import DecoderCompute
from .data import BatchStream, Packs, batch_data
from .learning import Learner, WEIGHT_DECAY
from .scheduling import matching_matrix_checkpoint, matching_schedule_checkpoint, strength_at


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gpu_memory(device):
    if device.type != "cuda":
        return {}
    return {name: function(device) for name, function in {
        "allocated_bytes": torch.cuda.memory_allocated, "reserved_bytes": torch.cuda.memory_reserved,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved,
    }.items()}


@torch.no_grad()
def evaluate(learner, rows, eos, microbatch):
    total = torch.zeros((), device=learner.device, dtype=torch.float64)
    count = 0
    weights = learner.discrete_weights(gradients=False) if learner.codes is not None else None
    for first in range(0, len(rows), microbatch):
        x, y, valid = batch_data(rows[first:first + microbatch], eos)
        logits = learner.logits(x.to(learner.device), weights)
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(learner.device).flatten(), reduction="sum")
        total += loss.double()
        count += valid
    nll = float(total) / count
    return {"nll": nll, "ppl": math.exp(nll), "evaluation_tokens": count}


def execute(config, experiment, dataset, runs, method, seed, rate, stage, device, resume=None, *, learner_factory=Learner):
    device = torch.device(device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    cuda = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = config["train"]["allow_tf32"] and cuda
    torch.backends.cudnn.allow_tf32 = config["train"]["allow_tf32"] and cuda
    torch.backends.cudnn.benchmark = False
    hardware = {"device": str(device), "platform": platform.platform(), "torch": str(torch.__version__),
                "cuda": torch.version.cuda, "tf32_enabled": torch.backends.cuda.matmul.allow_tf32,
                "forward_dtype": "float32", "gradient_dtype": "float32",
                "accumulation_dtype": config["train"].get("accumulation_dtype", "float32")}
    if cuda:
        props = torch.cuda.get_device_properties(device)
        hardware.update(gpu=props.name, vram_bytes=props.total_memory, capability=[props.major, props.minor],
                        tf32_supported=props.major >= 8)
    if config["train"].get("deterministic_replay", False):
        hardware.update(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                        cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled(),
                        flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
                        mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
                        math_sdp=torch.backends.cuda.math_sdp_enabled(),
                        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    packs = Packs(dataset)
    if (packs.manifest["context"], packs.manifest["vocab"]) != (config["model"]["context"], config["model"]["vocab"]):
        raise ValueError("Dataset and model specifications differ")
    rows, val = packs.split("train"), packs.split("validation")
    eos = packs.manifest["eos"]
    train = config["train"]
    batch, micro = train["batch_sequences"], train["microbatch_sequences"]
    compute = DecoderCompute.from_specification(config["model"]) if train.get("compute_accounting") else None
    sequence_length = rows.shape[1] - 1
    identity = {"dataset_sha256": packs.identity, "model": config["model"],
                "seed": seed, "method": method, "rate": rate, "batch": batch, "microbatch": micro,
                "warmup": train["warmup_updates"], "environment": {k: v for k, v in hardware.items() if k != "platform"}}
    rms_floor = train.get("minimum_code_rms") if method in ("D-counter-rms", "RMS-continuous", "RMS-QAT", "RMS-residual") else None
    observe_counter = train.get("counter_diagnostics", False) and method in ("D-counter", "D-counter-rms", "RMS-residual")
    if rms_floor is not None:
        identity["minimum_code_rms"] = rms_floor
    if observe_counter:
        identity["counter_diagnostics"] = True
    strength_schedule = train.get("strength_schedule")
    if strength_schedule is not None:
        identity["strength_schedule"] = strength_schedule
    finer_matrix_grid = train.get("finer_matrix_grid", False)
    if finer_matrix_grid:
        identity["matrix_grid"] = [-128, 112]
    matrix_pulse = train.get("matrix_pulse")
    if matrix_pulse is not None:
        threshold = matrix_pulse.get("threshold", 4)
        if type(threshold) is not int or not 1 <= threshold <= 7:
            raise ValueError("Invalid matrix counter threshold")
        identity["matrix_pulse"] = matrix_pulse
    matrix_signal = train.get("matrix_signal")
    if matrix_signal is not None:
        identity["matrix_signal"] = matrix_signal
    matrix_dynamics = train.get("matrix_dynamics")
    if matrix_dynamics is not None:
        identity["matrix_dynamics"] = matrix_dynamics
    width_switch = train.get("matrix_width_switch")
    if width_switch is not None:
        if matrix_pulse is None or matrix_dynamics is not None:
            raise ValueError("A width switch requires integer matrix pulse settings")
        old_width = matrix_pulse["width"]
        new_width = width_switch["new_width"]
        reset = width_switch.get("reset_counter", False)
        valid_width = 1 <= new_width <= old_width and (new_width < old_width or reset)
        if (matrix_pulse.get("threshold", 4) != 4 or strength_schedule is not None or not valid_width or old_width % new_width
                or width_switch["start_tokens"] <= 0 or not 0 < width_switch["new_strength"] <= 1):
            raise ValueError("Invalid matrix-width switch")
        identity["matrix_width_switch"] = width_switch
    if "memory_profile" in train:
        identity["memory_profile"] = train["memory_profile"]
    switch_record = None
    learner = learner_factory(config["model"], seed, method, rate, device, minimum_code_rms=rms_floor,
                      counter_diagnostics=observe_counter, finer_matrix_grid=finer_matrix_grid, matrix_pulse=matrix_pulse,
                      matrix_signal=matrix_signal, matrix_dynamics=matrix_dynamics)
    train_seconds = evaluation_seconds = checkpoint_seconds = 0.
    step = tokens = position = 0
    curve, diagnostics = [], []
    best = None
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        saved = checkpoint["identity"]
        max_batch_tokens = batch * config["model"]["context"]
        if not (matching_schedule_checkpoint(saved, identity, checkpoint, max_batch_tokens)
                or matching_matrix_checkpoint(saved, identity, checkpoint, max_batch_tokens)):
            raise ValueError("Checkpoint training identity differs from the requested run")
        if width_switch is not None:
            switch_record = checkpoint.get("matrix_switch_record")
            if switch_record is not None:
                learner.matrix_pulse = matrix_pulse | {"width": width_switch["new_width"]}
        learner.restore(checkpoint["learner"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        step, tokens, position = (checkpoint[key] for key in ("step", "tokens", "position"))
        curve, best = checkpoint["curve"], checkpoint["best"]
        diagnostics = checkpoint.get("diagnostic_history", [])
    if compute is not None:
        restored_compute = compute.snapshot(position, sequence_length)
        if position != step * batch:
            raise ValueError("Checkpoint input position differs from the fixed-batch shape")
        if resume and checkpoint.get("compute", restored_compute) != restored_compute:
            raise ValueError("Checkpoint compute accounting is inconsistent with the input shape")
        curve = [point | {"compute": compute.snapshot(point["step"] * batch, sequence_length)}
                 for point in curve]
    stream = BatchStream(rows, seed, position)

    def compute_record():
        return {"compute": compute.snapshot(stream.position, sequence_length)} if compute is not None else {}

    run_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + stage + "-" + method +
              "-" + str(seed) + "-" + uuid4().hex[:8])
    run = runs / experiment / run_id
    run.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    update_rule = {"bounds": [-8, 7], "counter_threshold": 4}
    if matrix_pulse is not None and "threshold" in matrix_pulse:
        update_rule["matrix_counter_threshold"] = matrix_pulse["threshold"]
    if finer_matrix_grid:
        update_rule.update(matrix_bounds=[-128, 112], matrix_scale_divisor=16,
                           initial_matrix_error=learner.initial_grid_errors)
    if learner.rms_continuous:
        update_rule.update(optimizer="continuous-RMS", weight_decay=0)
    elif learner.residual:
        update_rule.update(counter_dtype="float32", evidence="clipped-continuous", weight_decay=0)
    elif learner.sgd:
        update_rule.update(optimizer="SGD", momentum=0, decoupled_weight_decay=WEIGHT_DECAY)
    elif learner.optimizer is not None:
        update_rule.update(optimizer="AdamW", adamw_betas=[0.9, 0.999], adamw_weight_decay=WEIGHT_DECAY)
    write_json(run / "config.json", {"run_id": run_id, "commit": commit, "stage": stage, "config": config,
        "dataset": str(dataset), "training_identity": identity, "parameters": learner.parameters,
        "initial_quantization": learner.initial, "scales": learner.scales, "centers": learner.centers,
        "update_rule": update_rule,
        "environment": hardware, "resume": str(resume) if resume else None})
    print(f"{run.name} {hardware.get('gpu', device)} {learner.parameters:,} parameters", flush=True)
    elapsed_after_warmup = 0.
    tokens_after_warmup = 0
    started = time.perf_counter()
    peaks = {}
    warmup_memory = None
    initial_memory = gpu_memory(device)
    budget = config["budget"]
    smoke = stage == "smoke"
    limit = budget[stage + "_tokens"] if not smoke else math.inf
    max_steps = step + budget["smoke_updates"] if smoke else budget.get(stage + "_updates", math.inf)
    if train.get("single_data_pass") and max_steps * batch > len(rows):
        raise ValueError("The fixed-step budget would repeat rows from the training split")
    evaluations = train["pilot_validation_tokens"] if stage == "pilot" else train["validation_tokens"]
    checkpoints = train["checkpoint_interval_tokens"] if stage in ("main", "diagnosis") else math.inf
    final_checkpoint = str(resume) if resume else None
    sampled_steps = set(train["diagnostic_updates"])

    def record(flags, suffix=""):
        nonlocal best, final_checkpoint, evaluation_seconds, checkpoint_seconds
        if "evaluate" in flags:
            clock = time.perf_counter()
            result = evaluate(learner, val, eos, micro)
            evaluation_seconds += time.perf_counter() - clock
            point = {"step": step, "tokens": tokens, **result, **compute_record()}
            curve.append(point)
            print(json.dumps(point), flush=True)
        new_best = "evaluate" in flags and (best is None or curve[-1]["nll"] < best["nll"])
        if step and (new_best or "checkpoint" in flags):
            clock = time.perf_counter()
            path = run / f"checkpoint-{step:07d}{suffix}.pt"
            if new_best:
                best = {**curve[-1], "path": str(path)}
            data = {"identity": identity, "step": step, "tokens": tokens, "position": stream.position,
                    "curve": curve, "best": best, "learner": learner.state(), "cpu_rng": torch.get_rng_state(),
                    "diagnostic_history": diagnostics, **compute_record(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None}
            if width_switch is not None:
                data["matrix_switch_record"] = switch_record
            tmp = path.with_suffix(".tmp")
            torch.save(data, tmp)
            os.replace(tmp, path)
            final_checkpoint = str(path)
            checkpoint_seconds += time.perf_counter() - clock
        write_json(run / "progress.json", {"step": step, "tokens": tokens, "curve": curve,
            "best_trained_checkpoint": best, "last_checkpoint": final_checkpoint,
            "training_seconds": train_seconds, "evaluation_seconds": evaluation_seconds,
            "checkpoint_seconds": checkpoint_seconds, "memory_before_training": initial_memory,
            "memory_after_warmup": warmup_memory, "training_memory_peaks": peaks,
            "timed_tokens_after_warmup": tokens_after_warmup, "training_seconds_after_warmup": elapsed_after_warmup})

    if switch_record is not None:
        write_json(run / "matrix-width-switch.json", switch_record)
    if not resume:
        record({"evaluate"})
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    try:
        while tokens < limit and step < max_steps:
            if width_switch is not None and switch_record is None and tokens >= width_switch["start_tokens"]:
                clock = time.perf_counter()
                pre_switch = evaluate(learner, val, eos, micro)
                if curve[-1]["tokens"] == tokens and abs(pre_switch["nll"] - curve[-1]["nll"]) > 1e-5:
                    raise ValueError("The source validation NLL changed before the width switch")
                observations = learner.switch_matrix_pulse(width_switch["new_width"], reset=reset)
                post_switch = evaluate(learner, val, eos, micro)
                evaluation_seconds += time.perf_counter() - clock
                switch_record = {"step": step, "tokens": tokens, "before": pre_switch,
                                 "after": post_switch, "per_tensor": observations}
                write_json(run / "matrix-width-switch.json", switch_record)
                record({"checkpoint"}, "-post-width-switch")
                print(json.dumps({"width_switch": {key: value for key, value in switch_record.items()
                                                   if key != "per_tensor"}}), flush=True)
            before = tokens
            clock = time.perf_counter()
            x, y, valid = batch_data(stream.take(batch), eos)
            if compute is not None and x.shape != (batch, sequence_length):
                raise ValueError("Input shape differs from the fixed compute convention")
            reaches_eval = not smoke and any(before < n <= before + valid for n in evaluations)
            signal_sample = (step + 1) in sampled_steps or reaches_eval
            scheduled_rate = width_switch["new_strength"] if switch_record is not None else strength_at(
                tokens, rate, strength_schedule)
            current_rate = scheduled_rate * min(1., (step + 1) / max(1, train["warmup_updates"]))
            loss, diagnostic = learner.step(x, y, valid, micro, current_rate, signal_sample)
            synchronize(device)
            seconds = time.perf_counter() - clock
            train_seconds += seconds
            if step >= train["warmup_updates"]:
                elapsed_after_warmup += seconds
                tokens_after_warmup += valid
            if loss is None:
                raise FloatingPointError(f"Nonfinite training loss or gradient before update {step + 1}")
            step += 1
            tokens += valid
            if signal_sample:
                diagnostics.append({"step": step, "tokens": tokens, "loss": loss, "rate": current_rate,
                                    "per_tensor": diagnostic})
                write_json(run / "diagnostics.json", diagnostics)
            if step == train["warmup_updates"]:
                warmup_memory = gpu_memory(device)
            final = tokens >= limit or step >= max_steps
            flags = set()
            if final or reaches_eval:
                flags.add("evaluate")
            if final or before // checkpoints != tokens // checkpoints:
                flags.add("checkpoint")
            if flags:
                for key, value in gpu_memory(device).items():
                    peaks[key] = max(peaks.get(key, 0), value)
                record(flags)
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
    except Exception as exc:
        write_json(run / "failed.json", {"step": step, "tokens": tokens, "type": type(exc).__name__, "error": str(exc)})
        raise
    elapsed = time.perf_counter() - started
    fp32_workspace = {"decoded_weight_bytes": 4 * learner.parameters if learner.codes is not None or learner.qat else 0,
                      "gradient_bytes": 4 * learner.parameters}
    signal_bits = 2 * learner.parameters + 32 * len(learner.scales) if method == "sign-group" else None
    write_json(run / "done.json", {"run_id": run_id, "step": step, "tokens": tokens, "curve": curve,
        "best_trained_checkpoint": best, "final_checkpoint": final_checkpoint,
        "checkpoint_bytes": Path(final_checkpoint).stat().st_size, "capacity": learner.capacity(),
        "diagnostic_state_bytes": sum(value.numel() * value.element_size()
                                      for row in learner.audit.values() for value in row.values()),
        "fp32_workspace_tensor_sizes": fp32_workspace, "nominal_group_signal_bits": signal_bits,
        "training_seconds": train_seconds, "wall_seconds": elapsed, "test_used": False, **compute_record()})
    return run
