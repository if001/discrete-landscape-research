import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.baseline import Decoder, DiscreteWeights, evaluate, periodic_data
from landscape.paired import data_stats, measure_section, shape_similarity, shuffle_targets
from landscape.training import train_reference


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_grid(result):
    return {
        key: result[key] for key in (
            "anchor_loss", "std", "dft_low_energy_fraction", "dft_low_nrmse", "dct_low_nrmse"
        )
    }


def evaluate_checkpoint(model, saved, prior, scales, datasets, reference, smoke, directory):
    model.load_state_dict(saved["model"])
    discrete = DiscreteWeights(model, *prior["formats"]["int4"], scales=scales)
    batch_size = reference["batch_size"]
    fp32_d1 = sum(evaluate(model, datasets[key], batch_size) for key in ("d1_a", "d1_b")) / 2
    results = {}
    curves = {}
    for name, pair in prior["pairs"].items():
        axes = [(matrix, tuple(index)) for matrix, index in (prior["coordinates"][key] for key in pair)]
        states, anchor, grids, stats, similarity = measure_section(
            model, discrete, axes, datasets, batch_size, smoke
        )
        section = {"states": np.array(states), "anchor_index": np.array(anchor), **grids}
        temporary = directory / f"{name}.tmp.npz"
        np.savez_compressed(temporary, **section)
        temporary.replace(directory / f"{name}.npz")
        results[name] = {
            "axes": axes,
            "grid_points": math.prod(map(len, states)),
            "d1": audit_grid(stats["d1"]),
            "d0": audit_grid(stats["d0"]["d0_control"]),
            "similarity": similarity,
        }
        curves[name] = {
            condition: (grids[f"{condition}_a"] + grids[f"{condition}_b"]) / 2
            for condition in ("d1", "d0_control")
        }
    for name, values in model.state_dict().items():
        if not torch.equal(values, saved["model"][name]):
            raise RuntimeError(f"Candidate evaluation changed the reference model: {name}")
    loss_calls = sum(r["grid_points"] for r in results.values()) * len(datasets) + 2
    return {"fp32_d1_loss": fp32_d1, "clipping_rate": discrete.clipping_rate,
            "loss_evaluations": loss_calls, "sections": results}, curves


def run(config, prior, reference, args, output, base_checkpoints):
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model_config = reference["model"]
    base_seed = reference["seed"]
    datasets = {
        name: periodic_data(reference["data"][name], model_config["context"], model_config["vocab"], base_seed + offset)
        for name, offset in (("train", 1), ("validation", 2))
    }
    indices = torch.randperm(
        len(datasets["train"]), generator=torch.Generator().manual_seed(base_seed + 4)
    )[:reference["data"]["observation"]]
    d1 = datasets["train"][indices]
    d0 = shuffle_targets(d1, config["shuffle_seed"])
    cases = {
        f"{label}_{half}": shard.to(args.device)
        for label, tokens in (("d1", d1), ("d0_control", d0))
        for half, shard in zip(("a", "b"), tokens.chunk(2), strict=True)
    }
    for name, data in datasets.items():
        datasets[name] = data.to(args.device)
    calibration = Decoder(**model_config).to(device=args.device, dtype=torch.float32)
    calibration.load_state_dict(torch.load(base_checkpoints[config["stages"][-1]], map_location=args.device,
                                           weights_only=True)["model"])
    scales = DiscreteWeights(calibration, *prior["formats"]["int4"]).scales
    save_json(output / "observation-setup.json", {
        "indices": indices.tolist(), "d1": data_stats(d1, model_config["vocab"]),
        "d0": data_stats(d0, model_config["vocab"]), "shuffle_seed": config["shuffle_seed"],
        "int4_scales": scales, "calibration_checkpoint_sha256": checksum(base_checkpoints[config["stages"][-1]]),
        "training_data_seed": base_seed + 1, "training_batch_seed": base_seed,
    })
    seed_results = {}
    curves = {}
    training_tokens = 0
    training_steps = 0
    training_validation_calls = 0
    stages = config["stages"] if not args.smoke else [config["stages"][-1]]
    seeds = config["seeds"] if not args.smoke else [base_seed]
    for seed in seeds:
        torch.manual_seed(seed)
        model = Decoder(**model_config).to(device=args.device, dtype=torch.float32)
        seed_dir = output / f"seed-{seed}"
        seed_dir.mkdir()
        if seed == base_seed:
            checkpoints = base_checkpoints
        else:
            milestones, validation, tokens = train_reference(model, reference, datasets, seed_dir, base_seed)
            if milestones != config["stages"]:
                raise RuntimeError(f"Training milestones differ from E105 stages: {milestones}")
            checkpoints = {step: seed_dir / "checkpoints" / f"step-{step}.pt" for step in stages}
            training_tokens += tokens
            training_steps += reference["steps"]
            training_validation_calls += len(validation) * math.ceil(
                len(datasets["validation"]) / reference["batch_size"]
            )
        seed_results[seed] = {}
        for step in stages:
            directory = seed_dir / f"step-{step}"
            directory.mkdir()
            path = checkpoints[step]
            saved = torch.load(path, map_location=args.device, weights_only=True)
            if saved["step"] != step:
                raise RuntimeError(f"Unexpected training step in checkpoint: {path}")
            result, stage_curves = evaluate_checkpoint(
                model, saved, prior, scales, cases, reference, args.smoke, directory
            )
            result["checkpoint_sha256"] = checksum(path)
            save_json(directory / "summary.json", result)
            seed_results[seed][step] = result
            curves[seed, step] = stage_curves
            print(f"seed={seed} step={step}: {result['loss_evaluations']} evaluations", flush=True)
    similarities = {}
    for section in prior["pairs"]:
        similarities[section] = {"between_seeds": {}, "between_stages": {}}
        for step in stages:
            similarities[section]["between_seeds"][step] = {
                f"{a}:{b}": {
                    data: shape_similarity(curves[a, step][section][data], curves[b, step][section][data])
                    for data in ("d1", "d0_control")
                }
                for a, b in combinations(seeds, 2)
            }
        for seed in seeds:
            similarities[section]["between_stages"][seed] = {
                f"{a}:{b}": {
                    data: shape_similarity(curves[seed, a][section][data], curves[seed, b][section][data])
                    for data in ("d1", "d0_control")
                }
                for a, b in combinations(stages, 2)
            }
    calls = sum(x["loss_evaluations"] for by_step in seed_results.values() for x in by_step.values())
    split_size = len(d1) // 2
    return {
        "seeds": seed_results, "similarities": similarities, "observation_evaluations": calls,
        "observation_forward_calls": calls * math.ceil(split_size / reference["batch_size"]),
        "observation_tokens": calls * split_size * model_config["context"],
        "reference_training_tokens": training_tokens, "reference_training_forward_calls": training_steps,
        "reference_training_backward_calls": training_steps, "reference_validation_forward_calls": training_validation_calls,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed0-checkpoints", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = ROOT / "configs/experiments/E105.json"
    config = json.loads(config_path.read_bytes())
    prior_path = ROOT / config["reference_observation"]
    prior = json.loads(prior_path.read_bytes())
    reference_path = ROOT / prior["reference_config"]
    reference = json.loads(reference_path.read_bytes())
    base_checkpoints = {step: args.seed0_checkpoints / f"step-{step}.pt" for step in config["stages"]}
    for step, path in base_checkpoints.items():
        if checksum(path) != config["seed0_checkpoint_sha256"][str(step)]:
            parser.error(f"Seed 0 checkpoint SHA-256 mismatch at step {step}")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{reference['seed']}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E105" / run_id
    output.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": {str(p.relative_to(ROOT)): checksum(p) for p in (config_path, prior_path, reference_path)},
        "reference_run": prior["reference_run"], "seed0_checkpoint_sha256": config["seed0_checkpoint_sha256"],
        "seeds": config["seeds"] if not args.smoke else [reference["seed"]],
        "device": args.device, "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "numpy": np.__version__, "smoke": args.smoke,
    }
    save_json(output / "metadata.json", metadata)
    started = perf_counter()
    try:
        summary = run(config, prior, reference, args, output, base_checkpoints)
        summary["elapsed_seconds"] = perf_counter() - started
        save_json(output / "summary.json", summary)
        metadata["status"] = "completed"
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        raise
    finally:
        metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
        save_json(output / "metadata.json", metadata)
    print(output.resolve())


if __name__ == "__main__":
    main()
