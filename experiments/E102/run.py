import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.baseline import Decoder, DiscreteWeights, evaluate, periodic_data


CATEGORIES = ("same_neuron", "different_neuron", "linked_matrices", "different_layer")
OFFSETS = (-1, 1)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def coordinate(layer, matrix, neuron, channel):
    index = (neuron, channel) if matrix == "linear1" else (channel, neuron)
    return f"blocks.{layer}.{matrix}.weight", index


def sample_groups(discrete, reference, config, smoke):
    rng = np.random.default_rng(config["seed"])
    model = reference["model"]
    width, neurons, layers = model["width"], model["ff_width"], model["layers"]
    count = 1 if smoke else config["centers_per_layer_and_matrix"]
    used = set()
    groups = []
    for layer, matrix in product(range(layers), ("linear1", "linear2")):
        other_matrix = "linear2" if matrix == "linear1" else "linear1"
        for _ in range(count):
            for attempt in range(1000):
                neuron, channel = map(int, rng.integers([0, 0], [neurons, width]))
                alternate_channel = (channel + int(rng.integers(1, width))) % width
                alternate_neuron = (neuron + int(rng.integers(1, neurons))) % neurons
                other_layer = (layer + int(rng.integers(1, layers))) % layers
                axes = (
                    coordinate(layer, matrix, neuron, channel),
                    coordinate(layer, matrix, neuron, alternate_channel),
                    coordinate(layer, matrix, alternate_neuron, channel),
                    coordinate(layer, other_matrix, neuron, channel),
                    coordinate(other_layer, matrix, neuron, channel),
                )
                if used.isdisjoint(axes) and all(
                    discrete.minimum < discrete.codes[name][index].item() < discrete.maximum
                    for name, index in axes
                ):
                    break
            else:
                raise RuntimeError("Could not sample enough disjoint, interior FFN coordinates")
            used.update(axes)
            groups.append((layer, matrix, axes))
    return groups


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def measure_group(group_id, group, discrete, loss, anchor_loss):
    layer, matrix, axes = group
    single = []
    for name, index in axes:
        code = discrete.codes[name][index].item()
        values = [loss([(name, index, code + offset)]) for offset in OFFSETS]
        step = discrete.scales[name]
        single.append({
            "name": name, "index": index, "code": code, "step": step,
            "loss": values, "sensitivity_per_unit": rms(np.array(values) - anchor_loss) / step,
        })

    pairs = []
    center = single[0]
    for category, partner in zip(CATEGORIES, single[1:], strict=True):
        pair_losses = np.array([
            loss([
                (center["name"], center["index"], center["code"] + a),
                (partner["name"], partner["index"], partner["code"] + b),
            ])
            for a, b in product(OFFSETS, repeat=2)
        ]).reshape(2, 2)
        additive = np.add.outer(center["loss"], partner["loss"]) - anchor_loss
        interaction = pair_losses - additive
        change_rms = rms(pair_losses - anchor_loss)
        interaction_rms = rms(interaction)
        scale_product = center["step"] * partner["step"]
        pairs.append({
            "category": category, "partner": partner, "joint_loss": pair_losses.tolist(),
            "interaction": interaction.tolist(), "interaction_rms": interaction_rms,
            "interaction_per_step_product": interaction_rms / scale_product,
            "interaction_to_change": interaction_rms / change_rms if change_rms else None,
        })
    return {"group": group_id, "layer": layer, "matrix": matrix, "center": center, "pairs": pairs}


def summarize(groups, floor):
    rows = [(g, p) for g in groups for p in g["pairs"]]
    target = np.log10([max(p["interaction_per_step_product"], floor) for _, p in rows])
    base = np.array([
        [1, np.log10(max(g["center"]["sensitivity_per_unit"], floor)),
         np.log10(max(p["partner"]["sensitivity_per_unit"], floor)),
         int(g["matrix"] == "linear2"), g["layer"]]
        for g, p in rows
    ])
    relations = np.array([[p["category"] == c for c in CATEGORIES[1:]] for _, p in rows])
    group_ids = np.array([g["group"] for g, _ in rows])
    errors = {}
    for key, design in (("sensitivity", base), ("sensitivity_and_relation", np.c_[base, relations])):
        predicted = np.empty_like(target)
        for group_id in np.unique(group_ids):
            held_out = group_ids == group_id
            fit = np.linalg.lstsq(design[~held_out], target[~held_out], rcond=None)[0]
            predicted[held_out] = design[held_out] @ fit
        errors[key] = rms(predicted - target)

    summary = {}
    for index, category in enumerate(CATEGORIES):
        pairs = [g["pairs"][index] for g in groups]
        ratios = [p["interaction_to_change"] for p in pairs if p["interaction_to_change"] is not None]
        summary[category] = {
            "pairs": len(pairs),
            "median_partner_sensitivity_per_unit": float(np.median(
                [p["partner"]["sensitivity_per_unit"] for p in pairs]
            )),
            "median_interaction_rms": float(np.median([p["interaction_rms"] for p in pairs])),
            "median_interaction_per_step_product": float(np.median(
                [p["interaction_per_step_product"] for p in pairs]
            )),
            "median_interaction_to_change": float(np.median(ratios)) if ratios else None,
            "above_different_neuron_count": sum(
                g["pairs"][index]["interaction_per_step_product"]
                > g["pairs"][1]["interaction_per_step_product"]
                for g in groups
            ),
        }
    return summary, errors


def run(config, observation_config, reference, args, output):
    torch.manual_seed(config["seed"])
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    context = reference["model"]["context"]
    vocab = reference["model"]["vocab"]
    model = Decoder(**reference["model"]).to(device=args.device, dtype=torch.float32)
    saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(saved["model"])
    data = reference["data"]
    seed = reference["seed"]
    indices = torch.randperm(data["train"], generator=torch.Generator().manual_seed(seed + 4))
    indices = indices[: data["observation"]]
    observation = periodic_data(data["train"], context, vocab, seed + 1)[indices].to(args.device)
    batch_size = reference["batch_size"]
    fp32 = evaluate(model, observation, batch_size)
    if abs(fp32 - observation_config["reference_loss"]) > reference["replay_atol"]:
        raise RuntimeError(f"Reference observation loss differs: {fp32}")
    discrete = DiscreteWeights(model, *observation_config["formats"]["int4"])
    groups = sample_groups(discrete, reference, config, args.smoke)
    evaluations = 1

    def loss(changes):
        nonlocal evaluations
        with discrete.applied(changes):
            value = evaluate(model, observation, batch_size)
        if not math.isfinite(value):
            raise RuntimeError("Non-finite observation loss")
        evaluations += 1
        return value

    int4 = loss([])
    write_json(output / "observation-setup.json", {
        "fp32_loss": fp32, "int4_loss": int4, "scales": discrete.scales,
        "clipping_rate": discrete.clipping_rate, "observation_indices": indices.tolist(),
        "offsets": OFFSETS, "categories": CATEGORIES,
    })
    rows = []
    with (output / "observations.jsonl").open("x", buffering=1) as stream:
        for i, group in enumerate(groups):
            record = measure_group(i, group, discrete, loss, int4)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            rows.append(record)
    for name, param in model.state_dict().items():
        if not torch.equal(param, saved["model"][name]):
            raise RuntimeError(f"Perturbation changed the saved reference state: {name}")
    category_summary, errors = summarize(rows, config["interaction_floor"])
    return {
        "groups": len(rows), "pairs": len(rows) * len(CATEGORIES),
        "categories": category_summary, "held_out_group_log10_rmse": errors,
        "loss_evaluations": evaluations,
        "forward_calls": evaluations * math.ceil(len(observation) / batch_size),
        "evaluated_tokens": evaluations * len(observation) * context, "backward_calls": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = ROOT / "configs/experiments/E102.json"
    config = json.loads(config_path.read_bytes())
    observation_path = ROOT / config["reference_observation"]
    observation_config = json.loads(observation_path.read_bytes())
    reference_path = ROOT / observation_config["reference_config"]
    reference = json.loads(reference_path.read_bytes())
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != observation_config["checkpoint_sha256"]:
        parser.error("Checkpoint SHA-256 does not match the E000 reference")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['seed']}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E102" / run_id
    output.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (config_path, observation_path, reference_path)
        },
        "reference_run": observation_config["reference_run"], "checkpoint_sha256": checkpoint_hash,
        "seed": config["seed"], "device": args.device, "platform": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "smoke": args.smoke,
    }
    write_json(output / "metadata.json", metadata)
    start = perf_counter()
    try:
        summary = run(config, observation_config, reference, args, output)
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
