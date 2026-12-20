import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.baseline import Decoder, DiscreteWeights, evaluate, periodic_data


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def ranks(values):
    _, index, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[index]


def spearman(first, second):
    first, second = ranks(first), ranks(second)
    if first.std() == 0 or second.std() == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def low_loss_components(losses, width, tolerance):
    limit = min(losses) + tolerance
    remaining = {mask for mask, loss in enumerate(losses) if loss <= limit}
    count = len(remaining)
    sizes = []
    while remaining:
        pending = [remaining.pop()]
        size = 0
        while pending:
            mask = pending.pop()
            size += 1
            for bit in range(width):
                neighbor = mask ^ (1 << bit)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
        sizes.append(size)
    return {"low_states": count, "fraction": count / len(losses),
            "components": len(sizes), "largest_component": max(sizes)}


def measure_group(source, discrete, loss, anchor, tolerances):
    axes = [source["center"], *(pair["partner"] for pair in source["pairs"])]
    axis_keys = [(axis["name"], tuple(axis["index"])) for axis in axes]
    for axis, (name, index) in zip(axes, axis_keys, strict=True):
        if (
            axis["code"] != discrete.codes[name][index].item()
            or axis["step"] != discrete.scales[name]
        ):
            raise RuntimeError(f"E102 coordinate does not match INT4 reference: {name} {index}")
    active = [axis for axis in axes if axis["code"] != 0]
    width = len(active)
    losses = [anchor]
    for mask in range(1, 1 << width):
        losses.append(loss([
            (axis["name"], tuple(axis["index"]), 0)
            for i, axis in enumerate(active) if mask & (1 << i)
        ]))
    singles = [
        {"name": axis["name"], "index": axis["index"], "code": axis["code"],
         "weight_abs": abs(axis["code"]) * axis["step"],
         "local_sensitivity_per_unit": axis["sensitivity_per_unit"],
         "zero_loss_delta": losses[1 << i] - anchor}
        for i, axis in enumerate(active)
    ]
    return {
        "group": source["group"], "axes": active,
        "already_zero_axes": [axis for axis in axes if axis["code"] == 0],
        "loss_by_mask": losses, "single": singles,
        "low_loss": {str(t): low_loss_components(losses, width, t) for t in tolerances},
    }


def summarize(groups, config, anchor):
    primary = config["primary_loss_tolerance"]
    single = [item for group in groups for item in group["single"]]
    signed = np.array([item["zero_loss_delta"] for item in single])
    magnitude = np.abs(signed)
    local = [item["local_sensitivity_per_unit"] for item in single]
    weight = [item["weight_abs"] for item in single]
    group_sizes = defaultdict(list)
    for group in groups:
        losses = group["loss_by_mask"]
        width = len(group["axes"])
        full = losses[-1] - anchor
        additive = sum(item["zero_loss_delta"] for item in group["single"])
        group_sizes[width].append((full, abs(full - additive)))
    by_size = {
        width: {
            "groups": len(values), "median_full_zero_delta": float(np.median([x for x, _ in values])),
            "median_full_zero_additive_abs_error": float(np.median([x for _, x in values])),
            "full_zero_within_loss_tolerance": sum(x <= primary for x, _ in values),
        }
        for width, values in sorted(group_sizes.items())
    }
    low = {}
    for tolerance in config["loss_tolerances"]:
        rows = [g["low_loss"][str(tolerance)] for g in groups]
        low[str(tolerance)] = {
            "states": sum(x["low_states"] for x in rows),
            "multi_state_groups": sum(x["low_states"] > 1 for x in rows),
            "disconnected_groups": sum(x["components"] > 1 for x in rows),
            "median_fraction": float(np.median([x["fraction"] for x in rows])),
            "median_largest_component": float(np.median([x["largest_component"] for x in rows])),
        }
    top_count = math.ceil(len(single) / 5)
    return {
        "groups": len(groups), "states_including_shared_anchor": sum(len(g["loss_by_mask"]) for g in groups),
        "active_single_weights": len(single), "already_zero_weights": sum(len(g["already_zero_axes"]) for g in groups),
        "single_abs_delta_quantiles": dict(zip(
            ("median", "p90", "maximum"), np.quantile(magnitude, [0.5, 0.9, 1]).tolist(), strict=True
        )),
        "single_signed_delta_min_max": [float(signed.min()), float(signed.max())],
        "single_improved_beyond_primary_tolerance": int(np.count_nonzero(signed < -primary)),
        "single_within_primary_absolute_tolerance": int(np.count_nonzero(magnitude <= primary)),
        "single_top_20pct_abs_delta_share": float(np.sort(magnitude)[-top_count:].sum() / magnitude.sum())
        if magnitude.sum() else None,
        "spearman_abs_zero_delta_with_local_sensitivity": spearman(magnitude, local),
        "spearman_abs_zero_delta_with_weight_magnitude": spearman(magnitude, weight),
        "full_zero_by_group_size": by_size, "low_loss_by_tolerance": low,
    }


def run(config, observation_config, reference, records, args, output):
    torch.manual_seed(config["seed"])
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Decoder(**reference["model"]).to(device=args.device, dtype=torch.float32)
    saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(saved["model"])
    context, vocab = reference["model"]["context"], reference["model"]["vocab"]
    data, seed = reference["data"], reference["seed"]
    indices = torch.randperm(data["train"], generator=torch.Generator().manual_seed(seed + 4))[:data["observation"]]
    observation = periodic_data(data["train"], context, vocab, seed + 1)[indices].to(args.device)
    batch_size = reference["batch_size"]
    fp32 = evaluate(model, observation, batch_size)
    if abs(fp32 - observation_config["reference_loss"]) > reference["replay_atol"]:
        raise RuntimeError(f"FP32 observation loss differs: {fp32}")
    discrete = DiscreteWeights(model, *observation_config["formats"]["int4"])
    evaluations = 1

    def loss(changes):
        nonlocal evaluations
        with discrete.applied(changes):
            value = evaluate(model, observation, batch_size)
        if not math.isfinite(value):
            raise RuntimeError("Non-finite observation loss")
        evaluations += 1
        return value

    anchor = loss([])
    if abs(anchor - config["reference_int4_loss"]) > reference["replay_atol"]:
        raise RuntimeError(f"INT4 observation loss differs: {anchor}")
    write_json(output / "observation-setup.json", {
        "fp32_loss": fp32, "int4_loss": anchor, "scales": discrete.scales,
        "clipping_rate": discrete.clipping_rate, "observation_indices": indices.tolist(),
        "matrix_zero_fractions": {
            name: float((codes == 0).float().mean().item()) for name, codes in discrete.codes.items()
        },
        "primary_loss_tolerance": config["primary_loss_tolerance"],
    })
    groups = []
    with (output / "observations.jsonl").open("x", buffering=1) as stream:
        for source in records:
            group = measure_group(source, discrete, loss, anchor, config["loss_tolerances"])
            stream.write(json.dumps(group, allow_nan=False) + "\n")
            groups.append(group)
    repeat = loss([])
    if abs(repeat - anchor) > reference["replay_atol"]:
        raise RuntimeError("INT4 anchor did not reproduce")
    for name, param in model.state_dict().items():
        if not torch.equal(param, saved["model"][name]):
            raise RuntimeError(f"Masking changed the reference state: {name}")
    summary = summarize(groups, config, anchor)
    return summary | {
        "int4_anchor_repeat_abs_difference": abs(repeat - anchor),
        "loss_evaluations": evaluations,
        "forward_calls": evaluations * math.ceil(len(observation) / batch_size),
        "evaluated_tokens": evaluations * len(observation) * context, "backward_calls": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--e102-observations", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = ROOT / "configs/experiments/E103.json"
    config = json.loads(config_path.read_bytes())
    observation_path = ROOT / config["reference_observation"]
    observation_config = json.loads(observation_path.read_bytes())
    reference_path = ROOT / observation_config["reference_config"]
    reference = json.loads(reference_path.read_bytes())
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != observation_config["checkpoint_sha256"]:
        parser.error("Checkpoint SHA-256 does not match the E000 reference")
    e102_bytes = args.e102_observations.read_bytes()
    e102_hash = hashlib.sha256(e102_bytes).hexdigest()
    if e102_hash != config["reference_e102_observations_sha256"]:
        parser.error("Observation SHA-256 does not match the E102 reference")
    records = [json.loads(line) for line in e102_bytes.splitlines()]
    if args.smoke:
        records = records[:2]
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['seed']}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E103" / run_id
    output.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (config_path, observation_path, reference_path)
        },
        "reference_run": observation_config["reference_run"], "checkpoint_sha256": checkpoint_hash,
        "e102_run": config["reference_e102_run"], "e102_observations_sha256": e102_hash,
        "seed": config["seed"], "device": args.device, "platform": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "smoke": args.smoke,
    }
    write_json(output / "metadata.json", metadata)
    start = perf_counter()
    try:
        summary = run(config, observation_config, reference, records, args, output)
        summary["elapsed_seconds"] = perf_counter() - start
        summary["peak_cuda_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if args.device == "cuda" else None
        )
        write_json(output / "summary.json", summary)
        metadata["status"] = "completed"
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        raise
    finally:
        metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "metadata.json", metadata)
    print(output.resolve())


if __name__ == "__main__":
    main()
