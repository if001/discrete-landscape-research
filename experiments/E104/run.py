import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.baseline import Decoder, DiscreteWeights, evaluate, periodic_data
from landscape.paired import data_stats, measure_section, shuffle_targets


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(config, prior, reference, args, output):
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
    observation = periodic_data(data["train"], context, vocab, seed + 1)[indices]
    if len(observation) % 2:
        raise ValueError("The fixed observation set must split into two equal subsets")
    full_sets = {"d1": observation}
    for shuffle_seed in config["shuffle_seeds"]:
        full_sets[f"d0_{shuffle_seed}"] = shuffle_targets(observation, shuffle_seed)
    datasets = {
        f"{key}_{half}": values.to(args.device)
        for key, tokens in full_sets.items()
        for half, values in zip(("a", "b"), tokens.chunk(2), strict=True)
    }
    batch_size = reference["batch_size"]
    fp32 = sum(evaluate(model, datasets[key], batch_size) for key in ("d1_a", "d1_b")) / 2
    if abs(fp32 - prior["reference_loss"]) > reference["replay_atol"]:
        raise RuntimeError(f"Reference loss mismatch: {fp32}")

    discrete = DiscreteWeights(model, *prior["formats"]["int4"])
    write_json(output / "observation-setup.json", {
        "datasets": {key: data_stats(tokens, vocab) for key, tokens in full_sets.items()},
        "observation_indices": indices.tolist(), "split_size": len(observation) // 2,
        "fp32_d1_loss": fp32, "int4_scales": discrete.scales, "clipping_rate": discrete.clipping_rate,
    })
    arrays = {"observation_indices": indices.numpy()}
    arrays.update({f"{key}_tokens": tokens.numpy() for key, tokens in full_sets.items()})
    results = {}
    for section, keys in prior["pairs"].items():
        axes = [(name, tuple(index)) for name, index in (prior["coordinates"][key] for key in keys)]
        states, anchor, surfaces, stats, similarity = measure_section(
            model, discrete, axes, datasets, batch_size, args.smoke
        )
        if abs(stats["d1"]["anchor_loss"] - config["expected_int4_d1_loss"]) > reference["replay_atol"]:
            raise RuntimeError(f"INT4 D1 anchor differs from E101: {stats['d1']['anchor_loss']}")
        section_arrays = {f"{section}_{key}_loss": grid for key, grid in surfaces.items()}
        section_arrays[f"{section}_states"] = np.array(states)
        section_arrays[f"{section}_anchor_index"] = np.array(anchor)
        section_tmp = output / f"{section}.tmp.npz"
        np.savez_compressed(section_tmp, **section_arrays)
        section_tmp.replace(output / f"{section}.npz")
        arrays.update(section_arrays)
        results[section] = {"axes": axes, "states": states, "statistics": stats, "similarity": similarity}

    for name, param in model.state_dict().items():
        if not torch.equal(param, saved["model"][name]):
            raise RuntimeError(f"Candidate evaluation changed the saved reference state: {name}")
    np.savez_compressed(output / "observations.npz", **arrays)
    grid_points = sum(math.prod(map(len, result["states"])) for result in results.values())
    split_size = len(observation) // 2
    loss_calls = grid_points * len(datasets) + 2
    return {
        "sections": results, "grid_points": grid_points, "loss_evaluations": loss_calls,
        "forward_calls": loss_calls * math.ceil(split_size / batch_size),
        "evaluated_tokens": loss_calls * split_size * context, "backward_calls": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = ROOT / "configs/experiments/E104.json"
    config = json.loads(config_path.read_bytes())
    prior_path = ROOT / config["reference_observation"]
    prior = json.loads(prior_path.read_bytes())
    reference_path = ROOT / prior["reference_config"]
    reference = json.loads(reference_path.read_bytes())
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != prior["checkpoint_sha256"]:
        parser.error("Checkpoint SHA-256 does not match the configured reference")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['seed']}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E104" / run_id
    output.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (config_path, prior_path, reference_path)
        },
        "reference_run": prior["reference_run"], "checkpoint_sha256": checkpoint_hash,
        "seed": config["seed"], "device": args.device, "platform": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "smoke": args.smoke,
    }
    write_json(output / "metadata.json", metadata)
    start = perf_counter()
    try:
        summary = run(config, prior, reference, args, output)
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
