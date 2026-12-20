import argparse
import copy
import gzip
import itertools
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
sys.path.insert(0, str(ROOT))
from experiments.E501 import run as baseline
from experiments.E505.run import MutableCodes, landscape_step
from landscape.full_surface import FullSurface
from landscape.learning import IntegerState, datasets_for
from landscape.panels import write_json, sha256


def lattice(initial, scales4, levels, radius):
    low, high = -(levels//2), (levels - 1)//2
    scales = {name: 2 * radius * base / (levels - 1) for name, base in scales4.items()}
    centers = {name: scale * (0.5 if levels % 2 == 0 else 0.0) for name, scale in scales.items()}
    codes = {}
    clipped = 0
    for name, parameter in initial.named_parameters():
        if name in scales:
            normalized = (parameter.detach() - centers[name]) / scales[name]
            clipped += int(((normalized < low) | (normalized > high)).sum())
            codes[name] = normalized.round().clamp(low, high).to(torch.int8)
    count = sum(code.numel() for code in codes.values())
    return IntegerState(initial, codes, scales, (low, high), centers), clipped / count


def diagnostics(state, surface, batch, count, seed):
    integer = state.integer
    model = integer.model
    start = 0
    rng = np.random.default_rng(seed)
    observed_activations = {}
    registrations = []
    modules = dict(model.named_modules())

    def inputs(key):
        def hook(_module, inputs):
            value = inputs[0]
            observed_activations[key] = value.float().square().flatten(0, -2).mean(0).sqrt().numpy()
        return hook

    activation_map = {}
    try:
        for name in integer.names:
            module = name.rsplit(".", 1)[0]
            if name.endswith("in_proj_weight"):
                module = name.removesuffix(".in_proj_weight")
            if module in modules and module != "embedding" and not module.endswith(".out_proj"):
                activation_map[name] = module
                registrations.append(modules[module].register_forward_pre_hook(inputs(module)))
        baseline.token_loss(model, batch)
    finally:
        for handle in registrations:
            handle.remove()
    token_freq = torch.bincount(batch[:, :-1].flatten(), minlength=model.embedding.num_embeddings).float()
    token_freq /= token_freq.sum()
    anchor = float(baseline.token_loss(model, batch).item())
    probes = []
    for name in integer.names:
        image = integer.codes[name]
        for flat in rng.choice(image.numel(), count, replace=False):
            position = int(start + flat)
            coord = np.unravel_index(flat, tuple(image.shape))
            from_code = int(state.current[position])
            to_code = from_code + 1 if from_code < state.levels - 1 else from_code - 1
            moved = (np.array([position]), np.array([to_code], dtype=np.int16))
            delta = state.evaluate(batch, moved) - anchor
            activation = token_freq[coord[0]].item() if name == "embedding.weight" else (
                float(observed_activations[activation_map[name]][coord[1]]) if name in activation_map and
                activation_map[name] in observed_activations else None
            )
            probes.append({"parameter": name, "flat": position, "activation": activation,
                           "absolute_loss_difference_per_weight": abs(delta)/integer.scales[name],
                           "predicted_delta": surface.predict(moved[0], np.array([from_code]), moved[1], {}),
                           "actual_delta": delta})
        start += image.numel()
    return probes, 2 + len(probes)


def train_case(settings, experiment, reference, config, initial, scales4, data, kind, seed, precision, directory):
    directory.mkdir(parents=True)
    levels = experiment["precisions"][precision]
    radius = experiment["radius_in_int4_units"]
    integer, clipping = lattice(copy.deepcopy(initial), scales4, levels, radius)
    model = integer.model
    state = MutableCodes(integer)
    surface = FullSurface(len(state.current), settings["width"], settings["rate"], settings["damping"],
                          coordinates=np.linspace(-radius, radius, levels))
    origin = state.current.copy()
    count = experiment["proposal_count"]
    checkpoints = experiment["code_checkpoints"]
    rng = np.random.default_rng(seed + 50301)
    replay_rng = np.random.default_rng(seed + 50501)
    batch_rng = torch.Generator().manual_seed(config["data_seed"] + 100 + seed)
    probe_rng = torch.Generator().manual_seed(config["data_seed"] + 200 + seed)
    batch_size = config["batch_size"]
    indices = torch.randperm(len(data["train"]), generator=probe_rng)[:batch_size]
    probe_batch = data["train"][indices]
    changes = np.zeros(len(origin), dtype=np.int32)
    total_delta = np.zeros(len(origin), dtype=np.int32)
    flips = np.zeros(len(origin), dtype=np.int16)
    coverage = np.zeros(len(origin), dtype=bool)
    real_levels = np.linspace(-radius, radius, levels)
    scales = np.repeat(np.array(list(integer.scales.values())), np.diff(np.r_[0, integer.ends]))
    measures = {}
    phase_rows = []
    probes = {}
    selected = None
    selected_scores = None
    training_forwards = 0
    probe_forwards = 0
    elapsed = 0.

    def evaluate(step):
        nonlocal selected, selected_scores, probe_forwards
        val = baseline.metrics(model, data["validation"], batch_size)
        item = {"step": step, "training_forwards": training_forwards, "elapsed": elapsed, **val}
        if selected_scores is None or val["nll"] < selected_scores["nll"]:
            selected = baseline.snapshot("discrete", model, integer)
            selected_scores = item
        diag, num = diagnostics(state, surface, probe_batch, experiment["diagnostic_axes_per_matrix"], seed + 50700)
        probe_forwards += num
        probes[str(step)] = diag
        current = state.current.copy()
        initial_distance = np.abs(current.astype(np.int32) - origin)
        phase_rows.append(item | {
            "changes": int(changes.sum()), "unique_changed_fraction": float((changes > 0).mean()),
            "examined_fraction": float(coverage.mean()), "zero_fraction": float((real_levels[current] == 0).mean()),
            "endpoint_fraction": float(((current == 0) | (current == levels - 1)).mean()),
            "mean_absolute_weight_displacement": float(np.mean(initial_distance * scales)),
            "mean_cumulative_absolute_weight_change": float(np.mean(total_delta * scales)),
            "sign_flips": int(flips.sum()), "surface_bytes": surface.bytes()
        })
        for key, value in (("code_index", current), ("changes", changes.copy()), ("code_steps", total_delta.copy()),
                           ("sign_flips", flips.copy()), ("coverage", coverage.copy())):
            measures[f"{step}_{key}"] = value

    evaluate(0)
    with gzip.open(directory / "observations.jsonl.gz", "xt", compresslevel=3) as trace:
        for step in range(1, max(checkpoints) + 1):
            start = perf_counter()
            batch = data["train"][torch.randint(len(data["train"]), (batch_size,), generator=batch_rng)]
            row = landscape_step(state, surface, count, batch, rng, replay_rng, settings, True, False)
            elapsed += perf_counter() - start
            training_forwards += row["forwards"]
            for candidate in row["candidates"]:
                positions = np.asarray(candidate["axes"], dtype=np.intp)
                coverage[positions] = True
            if row["accepted_axes"]:
                best = min(row["candidates"], key=lambda candidate: candidate["loss"])
                positions = np.asarray(best["axes"], dtype=np.intp)
                old = np.asarray(best["old_codes"], dtype=np.int32)
                new = np.asarray(best["codes"], dtype=np.int32)
                changes[positions] += 1
                total_delta[positions] += np.abs(new - old)
                flips[positions] += real_levels[old] * real_levels[new] < 0
            trace.write(json.dumps({"step": step, **row}, allow_nan=False) + "\n")
            if step in checkpoints:
                evaluate(step)

    cp = directory / "selected-int-codes.pt"
    torch.save(selected, cp)
    np.savez_compressed(directory / "weight-activity.npz", **measures)
    torch.save({"surface": torch.from_numpy(surface.values), "state": baseline.snapshot("discrete", model, integer),
                "batch_rng": batch_rng.get_state(), "proposal_rng": rng.bit_generator.state,
                "replay_rng": replay_rng.bit_generator.state, "observations": len(surface.history)},
               directory / "end-state.pt")
    clone = IntegerState(copy.deepcopy(initial), selected, integer.scales, integer.bounds, integer.centers)
    test = baseline.metrics(clone.model, data["test"], batch_size)
    return {
        "dataset": kind, "seed": seed, "precision": precision, "phases": phase_rows, "selected": selected_scores,
        "initial_range_clipped_fraction": clipping, "test": test, "checkpoint_sha256": sha256(cp.read_bytes()),
        "probe_forwards": probe_forwards, "probes": probes, "fixed_indices": indices.tolist(),
        "lattice": {"bounds": integer.bounds, "scales": integer.scales, "centers": integer.centers,
                    "names": integer.names, "ends": integer.ends.tolist()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    experiment = json.loads((ROOT / "configs/experiments/E507.json").read_text())
    settings = json.loads((ROOT / experiment["surface_config"]).read_text())
    config = json.loads((ROOT / experiment["e501_config"]).read_text())
    reference = json.loads((ROOT / config["reference_config"]).read_text())
    if args.smoke:
        config.update(seeds=[0], datasets=["D1"])
        experiment.update(code_checkpoints=[0, 4], diagnostic_axes_per_matrix=1)
    elif args.seeds:
        config["seeds"] = args.seeds
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    scales4 = baseline.DiscreteWeights(baseline.Decoder(**reference["model"]), *config["int4_bounds"]).scales
    datasets = {kind: datasets_for(kind, config, reference) for kind in config["datasets"]}
    now = datetime.now(timezone.utc)
    output = args.output_root / "E507" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True)
    write_json(output / "config.json", {"experiment": experiment, "surface": settings, "base": config, "reference": reference})
    meta = {"status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__, "device": "cpu"}
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        rows = []
        for seed in config["seeds"]:
            torch.manual_seed(seed)
            initial = baseline.Decoder(**reference["model"])
            fixed = {name: value.detach().clone() for name, value in initial.named_parameters() if name not in scales4}
            torch.save(fixed, output / f"seed-{seed}-fixed.pt")
            for kind, precision in itertools.product(datasets, experiment["precisions"]):
                directory = output / kind / f"seed-{seed}" / precision
                result = train_case(settings, experiment, reference, config, initial, scales4, datasets[kind],
                                    kind, seed, precision, directory)
                write_json(directory / "result.json", result)
                rows.append(result)
                print(f"Completed {kind} seed {seed} {precision}", flush=True)
        write_json(output / "summary.json", {"results": rows, "elapsed_seconds": perf_counter() - start})
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        meta["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "metadata.json", meta)
    print(output.resolve())


if __name__ == "__main__":
    main()
