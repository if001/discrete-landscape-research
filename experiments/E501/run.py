import argparse
import copy
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.baseline import Decoder, DiscreteWeights, token_loss
from landscape.learning import IntegerState, Quantized, datasets_for, discrete_step, sample_subspace
from landscape.panels import sha256, write_json


@torch.no_grad()
def metrics(model, data, batch_size):
    was_training = model.training
    model.eval()
    loss = 0.
    correct = 0
    count = 0
    for batch in data.split(batch_size):
        logits = model(batch[:, :-1])
        targets = batch[:, 1:]
        loss += float(F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), reduction="sum").item())
        correct += int((logits.argmax(dim=-1) == targets).sum().item())
        count += targets.numel()
    model.train(was_training)
    return {"nll": loss / count, "perplexity": math.exp(loss / count), "accuracy": correct / count,
            "forwards": math.ceil(len(data) / batch_size), "tokens": count}


def snapshot(method, model, integer):
    if method == "fp32":
        return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    codes = model.codes() if method == "qat" else integer.codes
    return {name: q.detach().cpu().clone() for name, q in codes.items()}


def observe_snapshot(method, clone, state, scales, bounds, data, batch_size):
    if method == "fp32":
        clone.load_state_dict(state)
        return metrics(clone, data, batch_size)
    integer = IntegerState(clone, state, scales, bounds)
    return metrics(integer.model, data, batch_size)


def state_bytes(method, model, integer, optimizer):
    if method == "fp32":
        return sum(p.numel() * p.element_size() for p in model.parameters()) + optimizer_bytes(optimizer)
    if method == "qat":
        return sum(p.numel() * p.element_size() for p in model.model.parameters()) + optimizer_bytes(optimizer)
    return sum(code.numel() * code.element_size() for code in integer.codes.values()) + 8 * len(integer.scales)


def optimizer_bytes(optimizer):
    return sum(value.numel() * value.element_size() for state in optimizer.state.values()
               for value in state.values() if torch.is_tensor(value))


def arm(method, initial, scales, config, reference, device):
    model = copy.deepcopy(initial).to(device)
    if method == "fp32":
        optimizer = torch.optim.AdamW(model.parameters(), lr=reference["learning_rate"])
        return model, None, optimizer
    lattice = DiscreteWeights(model, *config["int4_bounds"], scales=scales)
    integer = IntegerState(model, lattice.codes, scales, config["int4_bounds"])
    if method == "qat":
        model = Quantized(model, scales, config["int4_bounds"])
        optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=reference["learning_rate"])
        return model, integer, optim
    return model, integer, None


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def train_step(method, model, integer, optimizer, batch, axis_rng, policy_rng, config):
    if method in ("fp32", "qat"):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = token_loss(model, batch)
        loss.backward()
        optimizer.step()
        if method == "qat":
            model.project()
        return {"loss": loss.item(), "forwards": 1, "backwards": 1}
    locations = sample_subspace(integer, axis_rng)
    return discrete_step(integer, batch, method, locations, policy_rng, config)


def trial(method, mode, seed, initial, scales, dataset, config, reference, device, directory):
    directory.mkdir(parents=True)
    model, integer, optimizer = arm(method, initial, scales, config, reference, device)
    assessor = copy.deepcopy(initial).to(device)
    batch_gen = torch.Generator().manual_seed(config["data_seed"] + 100 + seed)
    axis_rng, policy_rng = np.random.default_rng(seed + 50201), np.random.default_rng(seed + 50301)
    batch_size = config["batch_size"]
    batch_tokens = batch_size * (dataset["train"].shape[1] - 1)
    target_steps, target_seconds = config["data_steps"], config["training_seconds"]
    data_checkpoints = set(config["data_checkpoints"])
    time_checkpoints = list(config["time_checkpoints"])
    bounds = config["int4_bounds"]
    counters = {"steps": 0, "forwards": 0, "backwards": 0, "accepted": 0, "changed": 0}
    validation = []
    elapsed = 0.
    attempted = 0.
    rejected = {"seconds": 0.0, "forwards": 0, "backwards": 0}
    selected, selected_state = None, None

    def assess(state, seconds):
        nonlocal selected, selected_state
        scores = observe_snapshot(method, assessor, state, scales, bounds, dataset["validation"], batch_size)
        row = {"step": counters["steps"], "training_seconds": seconds,
               "processed_forward_tokens": counters["forwards"] * batch_tokens, **scores}
        if validation and validation[-1]["step"] == row["step"]:
            return
        validation.append(row)
        if selected is None or scores["nll"] < selected["nll"]:
            selected, selected_state = row, state

    latest = snapshot(method, model, integer)
    assess(latest, 0.0)
    with (directory / "steps.jsonl").open("x", buffering=1) as trace:
        while (mode == "equal_data" and counters["steps"] < target_steps) or (
            mode == "equal_time" and elapsed < target_seconds
        ):
            synchronize(device)
            start = perf_counter()
            indices = torch.randint(len(dataset["train"]), (batch_size,), generator=batch_gen)
            batch = dataset["train"][indices.to(device)]
            update = train_step(method, model, integer, optimizer, batch, axis_rng, policy_rng, config)
            synchronize(device)
            duration = perf_counter() - start
            attempted += duration
            if mode == "equal_time" and elapsed + duration > target_seconds:
                rejected = {"seconds": duration, "forwards": update["forwards"], "backwards": update["backwards"]}
                break
            elapsed += duration
            counters["steps"] += 1
            for key in ("forwards", "backwards", "accepted", "changed"):
                counters[key] += update.get(key, 0)
            trace.write(json.dumps({"step": counters["steps"], "elapsed": elapsed, **update},
                                   allow_nan=False) + "\n")
            if mode == "equal_time":
                latest = snapshot(method, model, integer)
                if time_checkpoints and elapsed >= time_checkpoints[0]:
                    assess(latest, elapsed)
                    while time_checkpoints and elapsed >= time_checkpoints[0]:
                        time_checkpoints.pop(0)
            elif counters["steps"] in data_checkpoints:
                latest = snapshot(method, model, integer)
                assess(latest, elapsed)

    if mode == "equal_data":
        latest = snapshot(method, model, integer)
    assess(latest, elapsed)
    test = observe_snapshot(method, assessor, selected_state, scales, bounds, dataset["test"], batch_size)
    filename = "selected-fp32.pt" if method == "fp32" else "selected-int4-codes.pt"
    torch.save(selected_state, directory / filename)
    discrete = method not in ("fp32", "qat")
    zero_fraction = None
    if method != "fp32":
        zero_fraction = sum(int((q == 0).sum()) for q in selected_state.values()) / sum(
            q.numel() for q in selected_state.values()
        )
    return {
        "seed": seed, "method": method, "mode": mode, "validation": validation,
        "selected": selected, "test": test, "selected_code_zero_fraction": zero_fraction,
        "training_steps": counters["steps"], "training_seconds": elapsed,
        "attempted_training_seconds": attempted, "deadline_overflow": rejected,
        "data_tokens": counters["steps"] * batch_tokens,
        "processed_forward_tokens": counters["forwards"] * batch_tokens,
        "backward_tokens": counters["backwards"] * batch_tokens,
        "training_forwards": counters["forwards"], "training_backwards": counters["backwards"],
        "validation_forwards": sum(row["forwards"] for row in validation),
        "validation_tokens": sum(row["tokens"] for row in validation),
        "test_forwards": test["forwards"], "logical_weight_optimizer_bytes": state_bytes(method, model, integer, optimizer),
        "accepted_steps_fraction": counters["accepted"] / counters["steps"] if discrete and counters["steps"] else None,
        "accepted_proposals_fraction": counters["accepted"] / (counters["forwards"] - counters["steps"])
        if discrete and counters["steps"] else None,
        "changed_codes": counters["changed"] if discrete else None,
        "matrix_code_count": sum(q.numel() for q in integer.codes.values()) if integer is not None else None,
        "selected_checkpoint_sha256": sha256((directory / filename).read_bytes()),
    }


def run(config, reference, device, output):
    # Fixed scales from a random, untrained seed-0 model.
    torch.manual_seed(0)
    calibration = Decoder(**reference["model"])
    scales = DiscreteWeights(calibration, *config["int4_bounds"]).scales
    data = {kind: {split: rows.to(device) for split, rows in datasets_for(kind, config, reference).items()}
            for kind in config["datasets"]}
    write_json(output / "setup.json", {
        "scales": scales, "bounds": config["int4_bounds"],
        "datasets": {kind: {split: {"sequences": len(rows),
                                    "start_phases": sorted(set(rows[:, 0].tolist()))}
                            for split, rows in splits.items()} for kind, splits in data.items()},
        "methods": config["methods"], "modes": config["modes"],
        "cpu_threads": reference["cpu_threads"],
    })
    results = []
    for seed in config["seeds"]:
        torch.manual_seed(seed)
        initial = Decoder(**reference["model"])
        fixed = {name: p.detach().cpu().clone() for name, p in initial.named_parameters() if name not in scales}
        torch.save(fixed, output / f"seed-{seed}-fixed.pt")
        initial_lattice = DiscreteWeights(initial, *config["int4_bounds"], scales=scales)
        torch.save(initial_lattice.codes, output / f"seed-{seed}-initial-codes.pt")
        for kind, mode, method in product(config["datasets"], config["modes"], config["methods"]):
            directory = output / kind / mode / f"seed-{seed}" / method
            result = trial(method, mode, seed, initial, scales, data[kind], config, reference, device, directory)
            result["dataset"] = kind
            write_json(directory / "result.json", result)
            results.append(result)
        print(f"Completed seed {seed}", flush=True)
    average_fields = ("data_tokens", "processed_forward_tokens", "backward_tokens", "training_seconds",
                      "accepted_steps_fraction", "accepted_proposals_fraction", "changed_codes",
                      "selected_code_zero_fraction", "logical_weight_optimizer_bytes")
    aggregates = {}
    for kind, mode, method in product(config["datasets"], config["modes"], config["methods"]):
        rows = [row for row in results if (row["dataset"], row["mode"], row["method"]) == (kind, mode, method)]
        scores = [row["test"]["nll"] for row in rows]
        aggregates[f"{kind}/{mode}/{method}"] = {
            "seeds": len(scores), "test_nll": float(np.mean(scores)), "test_nll_sd": float(np.std(scores)),
            "test_perplexity": float(np.mean([row["test"]["perplexity"] for row in rows])),
            "test_accuracy": float(np.mean([row["test"]["accuracy"] for row in rows])),
            **{key: float(np.mean(values)) if values else None for key in average_fields
               for values in [[row[key] for row in rows if row[key] is not None]]},
        }
    matched = {}
    token_budgets = [steps * config["batch_size"] * reference["model"]["context"]
                     for steps in config["matched_forward_steps"]]
    for kind, method in product(config["datasets"], config["methods"]):
        aligned = [row for row in results if (row["dataset"], row["mode"], row["method"]) == (kind, "equal_data", method)]
        matched[f"{kind}/{method}"] = {}
        for tokens in token_budgets:
            nlls = [point["nll"] for row in aligned for point in row["validation"]
                    if point["processed_forward_tokens"] == tokens]
            if len(nlls) != len(config["seeds"]):
                raise RuntimeError(f"Missing matched observation at {tokens} processed tokens")
            matched[f"{kind}/{method}"][tokens] = float(np.mean(nlls))
    return {"runs": len(results), "aggregate": aggregates, "matched_forward_tokens_validation_nll": matched,
            "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw = (ROOT / "configs/experiments/E501.json").read_bytes()
    config = json.loads(raw)
    ref_raw = (ROOT / config["reference_config"]).read_bytes()
    reference = json.loads(ref_raw)
    if args.smoke:
        config.update(seeds=[0], datasets=["D1"], data_steps=2, data_checkpoints=[0, 1, 2],
                      training_seconds=0.025, time_checkpoints=[0.01], matched_forward_steps=[])
    torch.set_num_threads(reference["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['seeds'][0]}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E501" / run_id
    output.mkdir(parents=True)
    meta = {"run_id": run_id, "status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": hashlib.sha256(raw).hexdigest(), "reference_config_sha256": sha256(ref_raw),
            "device": args.device, "numpy": np.__version__, "torch": torch.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS")}
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        result = run(config, reference, args.device, output)
        write_json(output / "summary.json", {**result, "elapsed_seconds": perf_counter() - start,
                                             "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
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
