"""E508 matched surface studies and fixed-observation replay."""

import argparse
import gzip
import itertools
import json
import os
import platform
import resource
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from landscape.learning import datasets_for
from landscape.panels import sha256, write_json
from landscape.surface_models import AxisSurface

REF_METHODS = {"fp32", "qat"}


class StudyCodes(legacy.MutableCodes):
    def refresh(self, surface, updated=()):
        items = surface.changed_rows.union(updated)
        if hasattr(surface, "paired_axes"):
            items.update(surface.paired_axes(items))
        if not items:
            return
        indices = np.fromiter(items, dtype=np.intp)
        rows = surface.context_rows(indices, self.current) if hasattr(surface, "context_rows") else surface.rows(indices)
        argmin = rows.argmin(axis=1)
        self.best_gain[indices] = rows[np.arange(len(indices)), argmin] - rows[np.arange(len(indices)),
                                                                               self.current[indices]]
        self.best_code[indices] = argmin


def surface_for(method, count, settings):
    if method == "uniform" or method in REF_METHODS:
        return None
    kind = method.removesuffix("_normalized").split("_")[0]
    return AxisSurface(count, settings["width"], settings["rate"], settings["damping"], kind=kind,
                       normalized=method.endswith("_normalized"))


def error_scores(predicted, actual, eps):
    predicted = np.asarray(predicted)
    actual = np.asarray(actual)
    difference = predicted - actual
    ranks = np.stack([rankdata(predicted), rankdata(actual)])
    pred_sign = np.sign(np.where(np.abs(predicted) > eps, predicted, 0.))
    actual_sign = np.sign(np.where(np.abs(actual) > eps, actual, 0.))
    informative = actual_sign != 0
    return {"mae": float(np.mean(np.abs(difference))), "rmse": float(np.sqrt(np.mean(difference**2))),
            "spearman": float(np.corrcoef(ranks)[0, 1]) if all(ranks.std(axis=1) > 0) else None,
            "sign_accuracy": float(np.mean(pred_sign[informative] == actual_sign[informative]))
            if informative.any() else None,
            "near_ties": int((~informative).sum()), "predicted_ties": int((pred_sign == 0).sum()),
            "best_gap": float(actual[np.argmin(predicted)] - actual.min())}


def diagnose(state, surface, batch, count, seed, eps):
    rng = np.random.default_rng(seed)
    observed = float(legacy.old.token_loss(state.integer.model, batch).item())
    results = {}
    distinct = set()
    for kind, size in (("single", 1), ("multi", 128), ("guided", 128)):
        rows = []
        for _ in range(count):
            if kind == "guided":
                axes, codes = legacy.guided(state, size, rng, distinct, global_scope=False)
            else:
                axes, codes = legacy.random_move(state.current, size, rng, False)
            distinct.add((tuple(axes), tuple(codes)))
            predicted = surface.predict_delta(state.current, axes, codes)
            actual = state.evaluate(batch, (axes, codes)) - observed
            rows.append({"axes": axes.tolist(), "codes": codes.tolist(), "predicted": predicted, "actual": actual})
        results[kind] = {"rows": rows, **error_scores([r["predicted"] for r in rows],
                                                     [r["actual"] for r in rows], eps)}
    return results, 1 + 3*count


def train_case(plan, settings, ref, config, initial, scales, dataset, seed, kind, method, limit, directory, clock,
               *, factory=surface_for, schedule=None, stepper=None):
    directory.mkdir(parents=True)
    model, integer, optimizer = legacy.build_arm(method, initial, scales, {}, config, ref)
    mutable = None if integer is None else StudyCodes(integer)
    surface = factory(method, len(mutable.current) if mutable else 0, settings)
    persistent = surface is not None and method != "rbf_reset"
    settings = dict(settings, replay=0 if method in {"rbf_reset", "rbf_no_replay"} else settings["replay"])
    batch_size = config["batch_size"]
    batch_tokens = batch_size * ref["model"]["context"]
    rng = np.random.default_rng(seed + 50301)
    replay = np.random.default_rng(seed + 50501)
    axis_rng = np.random.default_rng(seed + 50201)
    batches = torch.Generator().manual_seed(config["data_seed"] + 100 + seed)
    probe_rng = torch.Generator().manual_seed(config["data_seed"] + 200 + seed)
    fixed_batch = dataset["train"][torch.randperm(len(dataset["train"]), generator=probe_rng)[:batch_size]]
    diag = []
    probe_forwards = 0
    changes = 0
    observed_axes, changed_axes = set(), set()
    validation = []
    selected = None
    selected_state = None
    elapsed = 0.
    steps = forwards = backwards = 0
    overflow = None
    costs = {"proposal": 0., "fit": 0., "replay": 0.}
    transitions = []
    limits = set(plan["checkpoints"]) | {limit}
    time_points = iter((.25, .5, .75))
    next_time = next(time_points, None)

    def assess(state, labels=()):
        nonlocal selected, selected_state, probe_forwards
        scores = legacy.assess_codes(method, initial, state, scales, {}, config["int4_bounds"],
                                     dataset["validation"], batch_size)
        eval_forwards = scores.pop("forwards")
        row = {"step": steps, "forwards": forwards, "backwards": backwards, "forward_tokens": forwards*batch_tokens,
               "presented_tokens": steps*batch_tokens, "elapsed": elapsed, "forward_caps": list(labels),
               "surface_bytes": surface.bytes() if surface is not None else None,
               "examined_axes": len(observed_axes), "changed_axes": len(changed_axes), "changes": changes,
               "validation_forwards": eval_forwards, **scores}
        if validation and validation[-1]["step"] == steps:
            validation[-1]["forward_caps"].extend(labels)
            return
        validation.append(row)
        if selected is None or row["nll"] < selected["nll"]:
            selected, selected_state = row, state
        if not clock and surface is not None and (steps in limits or steps == 0):
            result, probes = diagnose(mutable, surface, fixed_batch, plan["probe_count"], seed + 50800, plan["epsilon"])
            probe_forwards += probes
            diag.append({"step": steps, "anchor": "current", **result})
            if steps == limit:
                _, past, _ = legacy.build_arm(method, initial, scales, {}, config, ref)
                past = StudyCodes(past)
                saved = set(surface.changed_rows)
                surface.changed_rows.update(range(len(past.current)))
                past.refresh(surface)
                surface.changed_rows = saved
                result, probes = diagnose(past, surface, fixed_batch, plan["probe_count"], seed + 50801, plan["epsilon"])
                probe_forwards += probes
                diag.append({"step": steps, "anchor": "initial", **result})

    state = legacy.old.snapshot(method, model, integer)
    assess(state)
    with gzip.open(directory/"observations.jsonl.gz", "xt", compresslevel=3) as trace:
        for step in range(1, limit + 1):
            start = perf_counter()
            if schedule is not None and surface is not None:
                event = schedule(surface, method, step, limit)
                if event is not None:
                    transitions.append({"step": step, "seconds": perf_counter()-start, **event})
            batch = dataset["train"][torch.randint(len(dataset["train"]), (batch_size,), generator=batches)]
            if method in REF_METHODS:
                result = legacy.old.train_step(method, model, integer, optimizer, batch, axis_rng, rng, config)
            elif stepper is not None:
                result = stepper(legacy, mutable, surface, method, batch, rng, replay, settings)
            else:
                result = legacy.landscape_step(mutable, surface, 128, batch, rng, replay, settings, persistent, False)
            duration = perf_counter() - start
            if clock and elapsed + duration > 1.0:
                overflow = {"seconds": duration, "forwards": result["forwards"], "backwards": result["backwards"]}
                break
            elapsed += duration
            steps = step
            forwards += result["forwards"]
            backwards += result["backwards"]
            if method not in REF_METHODS:
                changes += len(result["accepted_axes"])
                changed_axes.update(result["accepted_axes"])
                for candidate in result["candidates"]:
                    observed_axes.update(candidate["axes"])
                    costs["proposal"] += candidate["proposal_seconds"]
                    costs["fit"] += candidate["fit_seconds"]
                costs["replay"] += result["replay_seconds"]
            trace.write(json.dumps({"step": step, "elapsed": elapsed, **result}, allow_nan=False) + "\n")
            caps = [v for v in plan["forward_budgets"] if forwards <= v < forwards + result["forwards"]]
            if clock:
                state = legacy.old.snapshot(method, model, integer)
                if next_time is not None and elapsed >= next_time:
                    assess(state)
                    while next_time is not None and elapsed >= next_time:
                        next_time = next(time_points, None)
            elif step in limits or caps:
                assess(legacy.old.snapshot(method, model, integer), caps)
    if clock:
        assess(state)
    else:
        checkpoint = {"state": legacy.old.snapshot(method, model, integer), "batches": batches.get_state()}
        if surface is not None:
            checkpoint["surface"] = {k: torch.from_numpy(v) for k, v in surface.state_dict().items()}
        if mutable is not None and hasattr(mutable, "visits"):
            checkpoint["policy"] = {"visits": torch.from_numpy(mutable.visits),
                                    "residuals": torch.from_numpy(mutable.residuals)}
        if optimizer is not None:
            checkpoint["optimizer"] = optimizer.state_dict()
            checkpoint["forward_model"] = model.state_dict()
        checkpoint["rng"] = {"proposal": rng.bit_generator.state, "replay": replay.bit_generator.state}
        torch.save(checkpoint, directory/"end-state.pt")
    metrics = legacy.assess_codes(method, initial, selected_state, scales, {}, config["int4_bounds"],
                                  dataset["test"], batch_size)
    final = directory/"selected.pt"
    torch.save(selected_state, final)
    write_json(directory/"probes.json", diag)
    return {"dataset": kind, "seed": seed, "method": method, "validation": validation,
            "selected": selected, "test": metrics, "costs": costs, "overflow": overflow, "probe_forwards": probe_forwards,
            "forwards": forwards, "backwards": backwards, "checkpoint_sha256": sha256(final.read_bytes()),
            "damping": surface.damping if surface is not None else None, "transitions": transitions,
            "logical_model_bytes": sum(p.numel()*p.element_size() for p in (model.model if method == "qat" else model).parameters())
            if method in REF_METHODS else sum(p.numel()*p.element_size() for p in integer.codes.values()),
            "optimizer_bytes": legacy.old.optimizer_bytes(optimizer) if optimizer is not None else 0}


def offline(plan, settings, path, methods, smoke, *, factory=surface_for, schedule=None):
    raw = path.read_bytes()
    if sha256(raw) != plan["e503_sha256"]:
        raise ValueError("E503 archive checksum mismatch")
    with zipfile.ZipFile(path) as archive:
        records = json.loads(archive.read(plan["e503_run"] + "/context-observations.json"))
    cases = {}
    for record in records:
        key = record["condition"]
        if "held_out" in record:
            cases[key] = (record, [])
        else:
            cases[key][1].append(record)
    if smoke:
        cases = dict(list(cases.items())[:2])
    rows = []
    for key, (setup, phases) in cases.items():
        dim = len(setup["codes"])
        codes = np.asarray(setup["codes"], dtype=np.int16) + 8
        test = codes[np.arange(dim), np.asarray(setup["held_out"])]
        truth = np.diff(np.asarray(setup["held_out_losses"]).reshape(-1, 2), axis=1).ravel()
        rng = np.random.default_rng(50800)
        for method in methods:
            if method in REF_METHODS or method=="uniform":
                continue
            model = factory(method, dim, settings)
            seen = set()
            for phase in phases:
                t = perf_counter()
                event = schedule(model, method, phase["round"], len(phases)) if schedule is not None else None
                if method == "rbf_reset":
                    model.reset()
                    seen.clear()
                points = codes[np.arange(dim), np.asarray(phase["points"])]
                start = points[0]
                data = phase["losses"]
                for point, loss in zip(points[1:], data[1:], strict=True):
                    change = np.flatnonzero(start != point)
                    obs = tuple(start), tuple(point)
                    if obs not in seen:
                        model.observe(start, change, point[change], loss-data[0])
                        seen.add(obs)
                if method not in {"rbf_reset", "rbf_no_replay"}:
                    model.replay(rng, settings["replay"])
                elapsed = perf_counter() - t
                predictions = []
                for left, right in zip(test[::2], test[1::2], strict=True):
                    axes = np.flatnonzero(left != right)
                    predictions.append(model.predict_delta(left, axes, right[axes]))
                rows.append({"condition": key, "method": method, "round": phase["round"], "dimension": dim,
                             "observed": len(seen), "seconds": elapsed, "state_bytes": model.bytes(),
                             "transition": event,
                             **error_scores(predictions, truth, plan["epsilon"])})
    return rows


def main(experiment="E508", *, factory=surface_for, schedule=None, stepper=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT/"runs")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--clock", action="store_true")
    args = parser.parse_args()
    plan = json.loads((ROOT/f"configs/experiments/{experiment}.json").read_text())
    settings = json.loads((ROOT/plan["e505_config"]).read_text())
    config = json.loads((ROOT/plan["e501_config"]).read_text())
    ref = json.loads((ROOT/config["reference_config"]).read_text())
    methods = args.methods or (plan["pilot_methods"] if args.pilot or args.archive else plan["main_methods"])
    if args.smoke:
        config.update(seeds=[0], datasets=["D1"])
        plan["probe_count"] = 2
        methods = plan.get("smoke_methods", ["rbf", "linear", "dct4", "table", "rbf_reset","rbf_no_replay","uniform","qat"])
    elif args.seeds:
        config["seeds"] = args.seeds
    elif args.pilot:
        config["seeds"] = [0]
    limit = args.steps or (4 if args.smoke else plan["pilot_steps"] if args.pilot else plan["main_steps"])
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    now = datetime.now(timezone.utc)
    directory = args.output_root/experiment/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    meta = {"run_id": directory.name, "status": "running", "started_at": now.isoformat(),
            "commit": subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
            "device": "cpu", "affinity": sorted(os.sched_getaffinity(0)), "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform(), "python": platform.python_version()}
    write_json(directory/"metadata.json", meta)
    write_json(directory/"config.json", {"plan": plan,"settings": settings,"base": config,"reference": ref,
               "methods": methods, "steps": limit, "clock": args.clock, "archive": args.archive.name if args.archive else None})
    start = perf_counter()
    try:
        if args.archive:
            rows = offline(plan, settings, args.archive, methods, args.smoke, factory=factory, schedule=schedule)
        else:
            torch.manual_seed(0)
            scales = legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]), *config["int4_bounds"]).scales
            write_json(directory/"lattice.json", {"scales": scales, "bounds": config["int4_bounds"]})
            datasets = {kind: datasets_for(kind, config, ref) for kind in config["datasets"]}
            rows = []
            for seed in config["seeds"]:
                torch.manual_seed(seed)
                initial = legacy.old.Decoder(**ref["model"])
                torch.save({n: p.detach().clone() for n,p in initial.named_parameters() if n not in scales},
                           directory/f"seed-{seed}-fixed.pt")
                for kind, method in itertools.product(datasets, methods):
                    arm = directory/kind/f"seed-{seed}"/method
                    row = train_case(plan, settings, ref, config, initial, scales, datasets[kind], seed, kind, method,
                                     limit, arm, args.clock, factory=factory, schedule=schedule, stepper=stepper)
                    write_json(arm/"result.json", row)
                    rows.append(row)
                    print(f"Completed {kind} seed {seed} {method}", flush=True)
        write_json(directory/"summary.json", {"results": rows, "elapsed_seconds": perf_counter()-start,
                                             "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        meta["status"] = "completed"
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        meta["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(directory/"metadata.json", meta)
    print(directory.resolve())


if __name__ == "__main__":
    main()
