import argparse
import copy
import gzip
import itertools
import json
import platform
import resource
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
from landscape.learning import datasets_for, discrete_step, sample_subspace
from landscape.panels import sha256, write_json


def trial(initial, scales, data, kind, seed, method, plan, config, reference, directory):
    directory.mkdir(parents=True)
    model, integer, _ = baseline.arm(method, initial, scales, config, reference, "cpu")
    batch_size = config["batch_size"]
    batch_tokens = batch_size * (data["train"].shape[1] - 1)
    bounds = config["int4_bounds"]
    batch_rng = torch.Generator().manual_seed(config["data_seed"] + 100 + seed)
    axis_rng = np.random.default_rng(seed + 50201)
    policy_rng = np.random.default_rng(seed + 50301)
    steps = set(plan["step_checkpoints"])
    aligned = set(plan["forward_checkpoints"])
    examined = set()
    updated = set()
    changed = 0
    accepted = 0
    improvement = 0.0
    forwards = 0
    audits = []
    validation = []
    timings = {"training_with_audits_seconds": 0.0}
    selected_state = None
    selected = None

    def assess(step):
        nonlocal selected, selected_state
        score = baseline.metrics(model, data["validation"], batch_size)
        row = {"step": step, "training_forwards": forwards, "presented_tokens": step * batch_tokens,
               "forward_tokens": forwards * batch_tokens, "accepted_updates": accepted, "changes": changed,
               "unique_examined_axes": len(examined), "unique_changed_axes": len(updated),
               "cumulative_batch_loss_improvement": improvement, **score}
        validation.append(row)
        if selected is None or row["nll"] < selected["nll"]:
            selected_state = baseline.snapshot(method, model, integer)
            selected = row

    assess(0)
    with gzip.open(directory / "observations.jsonl.gz", "xt", compresslevel=3) as trace:
        for step in range(1, max(steps) + 1):
            start = perf_counter()
            indices = torch.randint(len(data["train"]), (batch_size,), generator=batch_rng)
            batch = data["train"][indices]
            locations = sample_subspace(integer, axis_rng)
            audit = method == "rbf" and (step == 1 or step % plan["audit_period"] == 0)
            result = discrete_step(integer, batch, method, locations, policy_rng, config, audit=audit)
            timings["training_with_audits_seconds"] += perf_counter() - start
            forwards += result["forwards"]
            examined.update(locations)
            if result["accepted"]:
                anchor = result["candidates"][0]["codes"]
                actual = tuple(integer.code(location) for location in locations)
                updated.update(location for location, before, after in zip(locations, anchor, actual, strict=True)
                               if before != after)
                accepted += 1
                changed += result["changed"]
            improvement += result["baseline"] - result["loss"]
            if audit:
                audits.append(result["oracle_audit"])
            trace.write(json.dumps({"step": step, **result}, allow_nan=False) + "\n")
            if step in steps or forwards in aligned:
                assess(step)

    for budget in aligned:
        if not any(row["training_forwards"] == budget for row in validation):
            raise ValueError(f"No aligned checkpoint for {method} at {budget} forwards")
    test = baseline.observe_snapshot(method, copy.deepcopy(initial), selected_state, scales, bounds, data["test"],
                                     batch_size)
    checkpoint = directory / "selected-int4-codes.pt"
    torch.save(selected_state, checkpoint)
    return {
        "dataset": kind, "seed": seed, "method": method, "validation": validation, "selected": selected, "test": test,
        "sha256": sha256(checkpoint.read_bytes()), **timings,
        "audit_count": len(audits), "audit_forwards": sum(a["extra_forwards"] for a in audits),
        "audit_mean_gap": float(np.mean([a["chosen_loss_gap"] for a in audits])) if audits else None,
        "audit_optimal_fraction": float(np.mean([a["chosen_loss_gap"] == 0 for a in audits])) if audits else None,
        "audit_mean_rank": [float(np.mean(ranks)) for ranks in zip(*(a["proposal_ranks"] for a in audits))]
        if audits else None,
    }


def run(plan, config, reference, output):
    torch.manual_seed(0)
    scales = baseline.DiscreteWeights(baseline.Decoder(**reference["model"]), *config["int4_bounds"]).scales
    data = {kind: datasets_for(kind, config, reference) for kind in config["datasets"]}
    write_json(output / "lattice.json", {"scales": scales, "bounds": config["int4_bounds"]})
    results = []
    for seed in config["seeds"]:
        torch.manual_seed(seed)
        initial = baseline.Decoder(**reference["model"])
        fixed = {name: p.detach().clone() for name, p in initial.named_parameters() if name not in scales}
        torch.save(fixed, output / f"seed-{seed}-fixed.pt")
        for kind, method in itertools.product(data, plan["methods"]):
            directory = output / kind / f"seed-{seed}" / method
            result = trial(initial, scales, data[kind], kind, seed, method, plan, config, reference, directory)
            write_json(directory / "result.json", result)
            results.append(result)
            print(f"Completed {kind} seed {seed} {method}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    plan = json.loads((ROOT / "configs/experiments/E502.json").read_text())
    config = json.loads((ROOT / plan["e501_config"]).read_text())
    reference = json.loads((ROOT / config["reference_config"]).read_text())
    if args.smoke:
        plan.update(step_checkpoints=[9], forward_checkpoints=[45], audit_period=2)
        config.update(seeds=[0], datasets=["D1"])
    elif args.pilot:
        config.update(seeds=[0])
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    now = datetime.now(timezone.utc)
    output = args.output_root / "E502" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True)
    write_json(output / "config.json", {"experiment": plan, "e501": config, "reference": reference})
    meta = {
        "status": "running", "started_at": now.isoformat(), "mode": "smoke" if args.smoke else "pilot" if args.pilot else "main",
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__,
        "python": platform.python_version(), "device": "cpu", "threads": reference["cpu_threads"],
    }
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        results = run(plan, config, reference, output)
        write_json(output / "summary.json", {"results": results, "elapsed_seconds": perf_counter() - start,
                                             "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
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
