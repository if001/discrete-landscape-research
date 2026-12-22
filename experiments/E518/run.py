"""Matched full-axis learning, including an affine-lattice short comparison."""

import argparse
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from experiments.E508.run import StudyCodes, surface_for, train_case
from experiments.E515.run import move
from landscape.joint_surface import JointSurface, Observation
from landscape.learning import datasets_for
from landscape.observation_policy import policy_step
from landscape.panels import sha256, write_json


class PoolSurface(JointSurface):
    """Expose the additive proposal table without modifying existing surfaces."""

    def __init__(self, axes, plan, *, joint=False):
        self.options = {"joint_width": plan["joint_width"] if joint else None, "max_bytes": plan["state_budget"]}
        super().__init__(axes, **self.options)
        self.changed_rows = set()

    def rows(self, axes):
        return self.values[axes]

    def reset(self):
        super().__init__(self.size, **self.options)
        self.changed_rows.clear()


def factory(method, axes, settings):
    if method.startswith("pool-"):
        return PoolSurface(axes, settings, joint=method in ("pool-joint", "pool-reset", "pool-joint-gibbs"))
    if method == "all-uniform512":
        return None
    if method in ("orthogonal-256-8", "random-512-4"):
        return surface_for("rbf", axes, settings)
    return surface_for(method, axes, settings)


def proposed_step(legacy_api, state, surface, method, batch, rng, replay, settings):
    if method in ("orthogonal-256-8", "random-512-4"):
        return policy_step(legacy_api, state, surface, method, batch, rng, replay, settings)
    if method == "all-uniform512":
        return query_pool(state, None, method, batch, rng, settings)
    if method.startswith("pool-"):
        return query_pool(state, surface, method, batch, rng, settings)
    return legacy_api.landscape_step(state, surface, 128, batch, rng, replay, settings, surface is not None, False)


def query_pool(state, surface, method, batch, rng, settings):
    from experiments.E517.run import candidate_pool
    from landscape.energy_proposals import choose

    base = state.current.astype(np.int8)
    baseline = float(legacy.old.token_loss(state.integer.model, batch).item())
    t = perf_counter()
    if method == "all-uniform512":
        candidates = [move(base, rng, 512) for _ in range(4)]
        estimates = np.zeros(4)
        selected = np.arange(4)
    else:
        if method == "pool-reset":
            surface.reset()
            state.best_gain.fill(0.)
            state.best_code[:] = base
        candidates = candidate_pool(surface, base, settings["pool_size"], rng, rng)
        estimates = np.asarray([surface.predict_delta(base, a, q) for a, q in candidates])
        selected = choose(estimates, 4, "gibbs" if method.endswith("-gibbs") else "minimum", rng)
    proposal_seconds = perf_counter() - t
    rows = []
    for i in selected:
        axes, codes = candidates[i]
        actual = state.evaluate(batch, (axes, codes))
        t = perf_counter()
        error = surface.update(Observation(base, axes, codes, actual - baseline)) if surface else None
        if surface is not None:
            surface.changed_rows.update(map(int, axes))
        rows.append({"axes": axes.tolist(), "codes": codes.tolist(), "old_codes": base[axes].tolist(),
                     "loss": actual, "delta_error": error, "predicted_delta": float(estimates[i]),
                     "proposal_seconds": proposal_seconds / len(selected), "fit_seconds": perf_counter() - t,
                     "axis_distance": int(np.abs(codes - base[axes]).astype(np.int64).sum())})
    best = min(rows, key=lambda row: row["loss"])
    accepted = best["axes"] if best["loss"] < baseline else []
    if accepted:
        state.set(accepted, best["codes"], accepted=True)
    if surface is not None:
        state.refresh(surface, updated=accepted)
        surface.changed_rows.clear()
    return {"anchor": baseline, "loss": min(baseline,best["loss"]), "forwards": 5, "backwards": 0,
            "accepted_axes": accepted, "candidates": rows, "replay_seconds": 0.}


def affine_experiment(initial, data, scales, ref, settings, learning, seed, method, out, steps):
    scales = dict(scales)
    centers = {}
    for name, parameter in initial.named_parameters():
        if name not in scales:
            norm = name.endswith("weight") and parameter.ndim == 1
            scales[name] = 1. / 32 if norm else 1. / 64
            centers[name] = 1. if norm else 0.
    model, integer, optimizer = legacy.build_arm(method, initial, scales, centers, learning, ref)
    mutable = StudyCodes(integer)
    field = factory(method, len(mutable.current), settings)
    write_json(out / "lattice.json", {"scales": scales, "bounds": learning["int4_bounds"], "centers": centers})
    rng = np.random.default_rng(seed + 50301)
    replay = np.random.default_rng(seed + 50501)
    axis_rng = np.random.default_rng(seed + 50201)
    batches = torch.Generator().manual_seed(learning["data_seed"] + 100 + seed)
    batch_size = learning["batch_size"]
    forwards = backwards = 0
    validation = []
    best = {}
    with gzip.open(out / "observations.jsonl.gz", "wt", compresslevel=3) as trace:
        for i in range(steps + 1):
            if i in (0, 32, 64, steps):
                weights = legacy.old.snapshot(method, model, integer)
                score = legacy.assess_codes(method, initial, weights, scales, centers, learning["int4_bounds"], data["validation"], batch_size)
                row = {"step": i, "training_forwards": forwards, "backwards": backwards, **score}
                if not best or row["nll"] < best["nll"]:
                    best = row
                    torch.save(weights, out / "selected.pt")
                validation.append(row)
            if i == steps:
                break
            batch = data["train"][torch.randint(len(data["train"]), (batch_size,), generator=batches)]
            if method == "qat":
                result = legacy.old.train_step(method, model, integer, optimizer, batch, axis_rng, rng, learning)
            else:
                result = proposed_step(legacy, mutable, field, method, batch, rng, replay, settings)
            forwards += result["forwards"]
            backwards += result["backwards"]
            trace.write(json.dumps({"step": i + 1, **result},allow_nan=False) + "\n")
    state = torch.load(out / "selected.pt", weights_only=True)
    torch.save({"state":legacy.old.snapshot(method, model, integer), "batches":batches.get_state(),
                "surface": {k: torch.from_numpy(v) for k,v in field.state_dict().items()} if field is not None else None,
                "rng": {"proposal":rng.bit_generator.state,"replay":replay.bit_generator.state},
                "forwards":forwards,"backwards":backwards,
                "forward_model":model.state_dict() if optimizer is not None else None,
                "optimizer":optimizer.state_dict() if optimizer is not None else None},out/"end-state.pt")
    test = legacy.assess_codes(method, initial, state, scales, centers, learning["int4_bounds"], data["test"], batch_size)
    return {"method":method,"forwards":forwards,"backwards":backwards,"validation":validation,"selected":best,
            "checkpoint_sha256":sha256((out/"selected.pt").read_bytes()),"test":test,
            "num_quantized":len(mutable.current),"non_matrix_parameters":len(centers)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--clock", action="store_true")
    p.add_argument("--affine", action="store_true")
    p.add_argument("--steps", type=int)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--output-root", type=Path, default=ROOT / "runs")
    args = p.parse_args()
    plan = json.loads((ROOT / "configs/experiments/E518.json").read_text())
    ref = json.loads((ROOT / plan["reference"]).read_text())
    learning = json.loads((ROOT / plan["learning"]).read_text())
    settings = json.loads((ROOT / plan["surface"]).read_text()) | {k: plan[k] for k in ("pool_size", "joint_width", "state_budget")}
    seeds = args.seeds or ([plan["pilot_seed"]] if args.smoke or args.pilot else plan["seeds"])
    cases = ["D1"] if args.smoke else plan["datasets"]
    limit = args.steps or (4 if args.smoke else 128 if args.pilot or args.affine else 512)
    methods = args.methods or (["rbf", "pool-joint", "pool-reset", "qat"] if args.smoke else
                               ["pool-additive", "pool-joint", "qat"] if args.affine else plan["methods"])
    if args.smoke:
        plan["probe_count"] = 2
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    scales = legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]), *learning["int4_bounds"]).scales
    data = {kind: datasets_for(kind, learning, ref) for kind in cases}
    now = datetime.now(timezone.utc)
    out = args.output_root / "E518" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out / "config.json", {"plan": plan, "reference": ref, "learning": learning, "settings": settings,
                                     "methods": methods, "seeds":seeds,"steps":limit,"clock":args.clock,"affine":args.affine})
    write_json(out / "lattice.json", {"scales":scales,"bounds":learning["int4_bounds"]})
    meta = {"status":"running", "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            "device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),"started_at":now.isoformat()}
    write_json(out / "metadata.json", meta)
    rows = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            initial = legacy.old.Decoder(**ref["model"])
            torch.save({name: parameter.detach().clone() for name, parameter in initial.named_parameters() if name not in scales},
                       out / f"seed-{seed}-fixed.pt")
            for kind, method in itertools.product(cases, methods):
                path = out / kind / f"seed-{seed}" / method
                if args.affine:
                    path.mkdir(parents=True)
                    result = affine_experiment(initial, data[kind], scales, ref, settings, learning, seed, method, path, limit)
                else:
                    result = train_case(plan, settings, ref, learning, initial, scales, data[kind], seed, kind, method, limit,
                                        path, args.clock, factory=factory, stepper=proposed_step)
                rows.append(result | {"dataset":kind,"seed":seed})
                write_json(out / "summary.json", {"results": rows})
                print(f"Completed {kind} {seed} {method}",flush=True)
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed",error=repr(error))
        raise
    finally:
        meta.update(ended_at=datetime.now(timezone.utc).isoformat(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__ == "__main__":
    main()
