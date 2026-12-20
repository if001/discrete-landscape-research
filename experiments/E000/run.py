import argparse
import hashlib
import json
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
from landscape.baseline import Decoder, DiscreteWeights, evaluate, loss_grid, periodic_data, token_loss


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def checkpoint(model, path, step):
    torch.save({"step": step, "model": model.state_dict()}, path)


def git_output(*args):
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def run(config, device, directory):
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Decoder(**config["model"]).to(device=device, dtype=torch.float32)
    context, vocab = (config["model"][key] for key in ("context", "vocab"))
    data = config["data"]
    seeds = {name: config["seed"] + offset for offset, name in enumerate(
        ("training_batches", "train", "validation", "test", "observation")
    )}
    datasets = {
        name: periodic_data(data[name], context, vocab, seeds[name]).to(device)
        for name in ("train", "validation", "test")
    }
    selected = torch.randperm(
        data["train"], generator=torch.Generator().manual_seed(seeds["observation"])
    )[: data["observation"]]
    observation = datasets["train"][selected.to(device)]
    batch_size = config["batch_size"]
    steps = config["steps"]
    milestones = sorted({0, steps // 2, steps})
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    batch_rng = torch.Generator().manual_seed(seeds["training_batches"])
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir()
    validation = {}
    tokens = 0

    with (directory / "metrics.jsonl").open("x", buffering=1) as log:
        for step in range(steps + 1):
            metrics = {"step": step, "training_tokens": tokens}
            if step:
                indices = torch.randint(data["train"], (batch_size,), generator=batch_rng)
                batch = datasets["train"][indices.to(device)]
                optimizer.zero_grad(set_to_none=True)
                loss = token_loss(model, batch)
                loss.backward()
                optimizer.step()
                tokens += batch_size * context
                metrics.update(train_loss=loss.item(), training_tokens=tokens)

            if step in milestones:
                validation[step] = evaluate(model, datasets["validation"], batch_size)
                metrics["validation_loss"] = validation[step]
                checkpoint(model, checkpoints / f"step-{step}.pt", step)
            print(json.dumps(metrics, allow_nan=False), file=log)

    baseline = evaluate(model, observation, batch_size)
    reloaded = Decoder(**config["model"]).to(device=device, dtype=torch.float32)
    saved = torch.load(checkpoints / f"step-{steps}.pt", map_location=device, weights_only=True)
    reloaded.load_state_dict(saved["model"])
    replay = evaluate(reloaded, observation, batch_size)
    if abs(replay - baseline) > config["replay_atol"]:
        raise RuntimeError("Checkpoint replay exceeded the loss tolerance")

    coordinates = [("output.weight", (0, 0)), ("output.weight", (0, 1))]
    discrete_results = {}
    grids = {}
    for label, minimum, maximum in (("int4", -8, 7), ("ternary", -1, 1)):
        discrete = DiscreteWeights(model, minimum, maximum)
        with discrete.applied():
            anchor = evaluate(model, observation, batch_size)
        result = {"anchor_loss": anchor, "scales": discrete.scales,
                  "clipping_rate": discrete.clipping_rate}
        states = list(range(minimum, maximum + 1))
        if label == "ternary":
            grid = np.array(
                loss_grid(model, discrete, coordinates, states, observation, batch_size)
            ).reshape(len(states), len(states))
            inverse = np.fft.ifft2(np.fft.fft2(grid))
            np.testing.assert_allclose(inverse, grid, atol=1e-12, rtol=0)
            grids.update(ternary_loss=grid, ternary_states=np.array(states),
                         observed=np.ones(grid.shape, dtype=bool))
            result["grid_evaluations"] = grid.size
            result["dft_round_trip_max_error"] = float(np.max(np.abs(inverse - grid)))
        discrete_results[label] = result

    for name, param in model.state_dict().items():
        if not torch.equal(param, saved["model"][name]):
            raise RuntimeError(f"Discrete evaluation changed the saved state: {name}")
    restored = evaluate(model, observation, batch_size)
    if abs(restored - baseline) > config["replay_atol"]:
        raise RuntimeError("Discrete evaluation changed the reference loss")

    test_loss = evaluate(model, datasets["test"], batch_size)
    np.savez_compressed(directory / "observations.npz", observation_indices=selected.numpy(), **grids)
    eval_sequences = len(milestones) * data["validation"] + data["test"] + 14 * len(observation)
    eval_forwards = (
        len(milestones) * ((data["validation"] + batch_size - 1) // batch_size)
        + (data["test"] + batch_size - 1) // batch_size
        + 14 * ((len(observation) + batch_size - 1) // batch_size)
    )
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_tokens": tokens,
        "training_forwards": steps,
        "training_backwards": steps,
        "evaluation_forwards": eval_forwards,
        "evaluation_tokens": eval_sequences * context,
        "validation_loss": validation,
        "test_loss": test_loss,
        "fp32_observation_loss": baseline,
        "checkpoint_replay_abs_error": abs(replay - baseline),
        "restored_abs_error": abs(restored - baseline),
        "discrete": discrete_results,
        "grid_coordinates": coordinates,
        "data_seeds": seeds,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/E000.json")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-config-copy", action="store_true",
                        help="Record the config path and hash without copying the config file")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    if args.smoke:
        config["steps"] = 2
        config["data"].update(train=32, validation=16, test=16, observation=4)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['seed']}_{uuid.uuid4().hex[:8]}"
    directory = args.output_root / "E000" / run_id
    directory.mkdir(parents=True)
    if not args.no_config_copy:
        save_json(directory / "config.json", config)
    metadata = {
        "run_id": run_id, "started_at": now.isoformat(), "status": "running",
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--porcelain"),
        "config_path": str(args.config.resolve().relative_to(ROOT))
        if args.config.resolve().is_relative_to(ROOT) else str(args.config),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(), ROOT / "src/landscape/baseline.py")
        },
        "device": device, "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "numpy": np.__version__, "smoke": args.smoke,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }
    save_json(directory / "metadata.json", metadata)
    start = perf_counter()
    try:
        summary = run(config, device, directory)
        summary["elapsed_seconds"] = perf_counter() - start
        summary["peak_cuda_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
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
