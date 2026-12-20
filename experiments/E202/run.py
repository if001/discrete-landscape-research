import argparse
import hashlib
import io
import json
import math
import os
import platform
import resource
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.baseline import Decoder, DiscreteWeights, periodic_data
from landscape.paired import measure_section, shuffle_targets
from landscape.reconstruction import compare_reconstructions, fit_columns, sparse_cosine, spectral_features
from landscape.surrogate import grid_kernel, predict_grid


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def collect(config, source, base_dir, directory, smoke):
    reference = json.loads((ROOT / "configs/experiments/E000.json").read_bytes())
    previous = json.loads((ROOT / config["reference_config"]).read_bytes())
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model_cfg = reference["model"]
    seed = reference["seed"]
    train = periodic_data(reference["data"]["train"], model_cfg["context"], model_cfg["vocab"], seed + 1)
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + 4))[:reference["data"]["observation"]]
    ordered = train[indices]
    shuffled = shuffle_targets(ordered, previous["shuffle_seed"])
    data = dict(zip(("d1_a", "d1_b", "d0_control_a", "d0_control_b"),
                    [*ordered.chunk(2), *shuffled.chunk(2)], strict=True))
    archive_root = config["source_run"]
    seeds = config["tuning_seeds"] + config["evaluation_seeds"]
    surfaces = {}
    calls = 0
    hashes = {}
    with zipfile.ZipFile(io.BytesIO(source)) as bundle:
        previous_results = json.loads(bundle.read(f"{archive_root}/summary.json"))["seeds"]
        for current in seeds:
            for step in config["steps"]:
                if current == 0:
                    payload = (base_dir / f"step-{step}.pt").read_bytes()
                else:
                    payload = bundle.read(f"{archive_root}/seed-{current}/checkpoints/step-{step}.pt")
                digest = sha(payload)
                if digest != previous_results[str(current)][str(step)]["checkpoint_sha256"]:
                    raise ValueError("Checkpoint does not match the E105 manifest")
                hashes[f"s{current}_t{step}"] = digest
                model = Decoder(**model_cfg)
                saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                model.load_state_dict(saved["model"])
                scale_manifest = json.loads(bundle.read(f"{archive_root}/observation-setup.json"))
                discrete = DiscreteWeights(model, -8, 7, scales=scale_manifest["int4_scales"])
                section_data = {}
                for name, pairs in config["sections"].items():
                    axes = [(param, tuple(index)) for param, index in pairs]
                    states, _, grids, _, _ = measure_section(
                        model, discrete, axes, data, reference["batch_size"], smoke
                    )
                    calls += len(states[0]) * len(states[1]) * len(data)
                    for label in ("d1", "d0_control"):
                        key = f"s{current}_t{step}_{name}_{label}"
                        surfaces[key] = (grids[f"{label}_a"] + grids[f"{label}_b"]) / 2
                        section_data[key] = surfaces[key]
                for name, param in model.state_dict().items():
                    if not torch.equal(param, saved["model"][name]):
                        raise RuntimeError(f"Reference parameter changed: {name}")
                np.savez_compressed(directory / f"s{current}_t{step}.npz", **section_data)
    np.savez_compressed(directory / "surfaces.npz", **surfaces)
    return surfaces, {
        "grid_forward_calls": calls, "grid_tokens": calls * len(data["d1_a"]) * model_cfg["context"],
        "checkpoint_hashes": hashes, "surface_count": len(surfaces),
        "fixed_scale_sha256": sha(json.dumps(scale_manifest["int4_scales"], sort_keys=True).encode())
    }


def make_methods(config, size):
    cos = spectral_features(size, "cosine")
    fourier = spectral_features(size, "fourier")
    coords = np.indices((size, size)).reshape(2, -1).T
    coords = coords - coords.mean(axis=0)
    coords = coords / np.linalg.norm(coords, axis=0)
    kernels = {scale: grid_kernel((size, size), scale, 0.0) for scale in config["length_scales"]}
    return {
        "rbf": (list(product(config["length_scales"], config["ridges"])),
                lambda obs, val, p: predict_grid(kernels[p[0]], obs, val, p[1])),
        "affine": ([(2, ridge) for ridge in config["ridges"]],
                   lambda obs, val, p: fit_columns(coords, obs, val, p[1])),
        "cosine": (list(product(config["feature_counts"], config["ridges"])),
                   lambda obs, val, p: fit_columns(cos[:, :p[0]], obs, val, p[1])),
        "fourier": (list(product(config["feature_counts"], config["ridges"])),
                    lambda obs, val, p: fit_columns(fourier[:, :p[0]], obs, val, p[1])),
        "sparse_cosine": (list(product(config["sparse_counts"], config["ridges"])),
                          lambda obs, val, p: sparse_cosine(cos[:, :32], obs, val, p[0], p[1])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--seed0-checkpoints", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw = (ROOT / "configs/experiments/E202.json").read_bytes()
    config = json.loads(raw)
    source = args.source_archive.read_bytes()
    if sha(source) != config["source_archive_sha256"]:
        parser.error("E105 archive SHA-256 mismatch")
    if args.smoke:
        config.update(steps=[200], evaluation_seeds=[1], sections={"qk_l0": config["sections"]["qk_l0"]},
                      budgets=[4], tuning_masks=[20311], evaluation_masks=[20321])
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['evaluation_masks'][0]}_{uuid.uuid4().hex[:8]}"
    directory = args.output_root / "E202" / run_id
    directory.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "status": "running", "started_at": now.isoformat(), "smoke": args.smoke,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": sha(raw), "source_archive_sha256": sha(source), "source_run": config["source_run"],
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "platform": platform.platform(), "device": "cpu",
        "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS"), "omp_threads": os.getenv("OMP_NUM_THREADS"),
    }
    write_json(directory / "metadata.json", metadata)
    start = perf_counter()
    try:
        surfaces, setup = collect(config, source, args.seed0_checkpoints, directory, args.smoke)
        write_json(directory / "surface-setup.json", setup)
        methods = make_methods(config, next(iter(surfaces.values())).shape[0])
        results = compare_reconstructions(config, surfaces, directory, methods)
        write_json(directory / "summary.json", {
            **setup, **results, "elapsed_seconds": perf_counter() - start,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
        metadata["status"] = "completed"
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        raise
    finally:
        metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(directory / "metadata.json", metadata)
    print(directory.resolve())


if __name__ == "__main__":
    main()
