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
from landscape.baseline import Decoder, DiscreteWeights, evaluate, loss_grid, periodic_data
from landscape.spectra import analyze


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(config, reference, checkpoint, device, directory, smoke):
    torch.manual_seed(config["seed"])
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Decoder(**reference["model"]).to(device=device, dtype=torch.float32)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    data = reference["data"]
    context = reference["model"]["context"]
    seed = reference["seed"]
    train = periodic_data(data["train"], context, reference["model"]["vocab"], seed + 1)
    selected = torch.randperm(data["train"], generator=torch.Generator().manual_seed(seed + 4))
    selected = selected[: data["observation"]]
    observation = train[selected].to(device)
    batch_size = reference["batch_size"]
    baseline = evaluate(model, observation, batch_size)
    if abs(baseline - config["reference_loss"]) > reference["replay_atol"]:
        raise RuntimeError(f"Reference loss differs on the fixed observation set: {baseline}")
    coordinates = {
        key: (name, tuple(index)) for key, (name, index) in config["coordinates"].items()
    }
    sections = {key: [key] for key in coordinates} | config["pairs"]
    grids = {"observation_indices": selected.numpy()}
    details = {}
    evaluations = 1
    chunks = directory / "observations"
    chunks.mkdir()
    for label, (lower, upper) in config["formats"].items():
        if smoke and label != "ternary":
            continue
        discrete = DiscreteWeights(model, lower, upper)
        states = list(range(lower, upper + 1))
        grids[f"{label}_states"] = np.array(states)
        with discrete.applied():
            anchor_loss = evaluate(model, observation, batch_size)
        evaluations += 1
        details[label] = {
            "anchor_loss": anchor_loss, "scales": discrete.scales,
            "clipping_rate": discrete.clipping_rate, "sections": {},
        }
        for section, keys in sections.items():
            start = perf_counter()
            axes = [coordinates[key] for key in keys]
            anchor = [discrete.codes[name][index].item() - lower for name, index in axes]
            losses = loss_grid(model, discrete, axes, states, observation, batch_size)
            grid = np.asarray(losses).reshape((len(states),) * len(axes))
            if not np.isfinite(grid).all() or abs(grid[tuple(anchor)] - anchor_loss) > reference["replay_atol"]:
                raise RuntimeError(f"Invalid loss grid for {label}/{section}")
            stats = analyze(grid, anchor)
            stats.update(
                coordinates=axes, evaluations=grid.size, elapsed_seconds=perf_counter() - start,
                axis_step=[discrete.scales[name] for name, _ in axes],
            )
            mask = np.ones(grid.shape, dtype=bool)
            key = f"{label}_{section}"
            temporary = chunks / f"{key}.tmp.npz"
            np.savez_compressed(temporary, states=states, loss=grid, observed=mask)
            temporary.replace(chunks / f"{key}.npz")
            save_json(chunks / f"{key}.json", stats)
            grids[f"{key}_loss"] = grid
            grids[f"{key}_observed"] = mask
            details[label]["sections"][section] = stats
            evaluations += grid.size
    for name, param in model.state_dict().items():
        if not torch.equal(param, saved["model"][name]):
            raise RuntimeError(f"Candidate evaluation changed the reference state: {name}")
    np.savez_compressed(directory / "observations.npz", **grids)
    return {
        "fp32_observation_loss": baseline, "reference_abs_difference": abs(baseline - config["reference_loss"]),
        "formats": details, "loss_evaluations": evaluations,
        "forward_calls": evaluations * math.ceil(len(observation) / batch_size),
        "evaluated_tokens": evaluations * len(observation) * context,
        "backward_calls": 0, "observation_indices": selected.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/E101.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw_config = args.config.read_bytes()
    config = json.loads(raw_config)
    reference_path = ROOT / config["reference_config"]
    raw_reference = reference_path.read_bytes()
    checkpoint_sha256 = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_sha256 != config["checkpoint_sha256"]:
        parser.error("Checkpoint SHA-256 does not match the configured reference")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['seed']}_{uuid.uuid4().hex[:8]}"
    directory = args.output_root / "E101" / run_id
    directory.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config": str(args.config.resolve().relative_to(ROOT)),
        "config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "reference_config_sha256": hashlib.sha256(raw_reference).hexdigest(),
        "reference_run": config["reference_run"], "checkpoint_sha256": checkpoint_sha256,
        "device": args.device, "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "numpy": np.__version__, "smoke": args.smoke,
    }
    save_json(directory / "metadata.json", metadata)
    start = perf_counter()
    try:
        summary = run(config, json.loads(raw_reference), args.checkpoint, args.device, directory, args.smoke)
        summary["elapsed_seconds"] = perf_counter() - start
        summary["peak_cuda_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if args.device == "cuda" else None
        )
        save_json(directory / "summary.json", summary)
        metadata["status"] = "completed"
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        raise
    finally:
        metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
        save_json(directory / "metadata.json", metadata)
    print(directory.resolve())


if __name__ == "__main__":
    main()
