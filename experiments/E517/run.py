"""Finite-ensemble query selection, comparing identical field and budgets."""

import argparse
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E514.run import artificial_energy, difference, field, metrics, predictions, write_json
from landscape.energy_proposals import choose, distribution_metrics, temperature
from landscape.joint_surface import JointSurface, Observation, directions


def policy_conditions(config, pilot):
    for policy in config["policies"]:
        factors = config["temperature_factors"] if pilot and policy.startswith("gibbs") else [1.]
        for factor in factors:
            yield policy, factor


def grid_case(config, field_plan, seed, dim, regime, smoke, pilot):
    rng = np.random.default_rng([seed, dim])
    choices = np.arange(16, dtype=np.int8) if dim == 2 else np.array([2, 8, 13], np.int8)
    grid = np.asarray(list(itertools.product(choices, repeat=dim)), dtype=np.int8)
    optimum = rng.choice(choices, dim)
    latent = directions(dim, min(dim, 4), rng)
    energies = artificial_energy(grid, optimum, latent, regime)
    grid_min = float(energies.min())
    grid_range = float(energies.max() - grid_min)
    lookup = rng.permutation(len(grid))
    anchor = lookup[0]
    train = lookup[1:1 + config["initial_observations"]]
    reserve = lookup[1 + config["initial_observations"]:]
    base = grid[anchor]
    rows = []
    temperature_scale = None
    for method in ("rbf", "joint", "mode8"):
        surface = field(method, dim, field_plan, np.random.default_rng(seed + 113), 1.)
        for i in train:
            surface.update(difference(base, grid[i], energies[i] - energies[anchor]))
        predicted = predictions(surface, base, grid)
        estimate, actual = predicted[reserve], energies[reserve] - energies[anchor]
        if temperature_scale is None:
            temperature_scale = temperature(predicted, 1.)
        distribution = distribution_metrics(predicted, energies, temperature_scale)
        rows.append({"diagnostic": "distribution", "field": method, "seed": seed, "dimension": dim, "regime": regime,
                     "observations": len(train), "state_bytes": surface.bytes(), **distribution,
                     **metrics(estimate, actual)})
        budgets = [[32, 4]] if smoke else config["candidate_budgets"]
        for requested, query in budgets:
            pool = reserve[:requested]
            for policy, factor in policy_conditions(config, pilot):
                selected = choose(predicted[pool], query, policy, np.random.default_rng(seed + 437), factor,
                                  config["exploration_fraction"])
                measured = energies[pool[selected]]
                best = float(measured.min())
                rows.append({"diagnostic": "query", "field": method, "seed": seed, "dimension": dim, "regime": regime,
                             "policy": policy, "factor": factor, "pool": len(pool), "queries": query,
                             "best_loss": best, "normalized_grid_regret": (best - grid_min) / grid_range if grid_range else 0.,
                             "within_pool_regret": float(measured.min() - energies[pool].min()),
                             "state_bytes": surface.bytes(), "selected_indices": pool[selected].tolist()})
    return rows


def candidate_pool(model, base, count, rng, rng_pattern):
    # Separate candidate RNG and selector RNG keep the query policies comparable.
    from experiments.E515.run import move
    from landscape.observation_policy import bounded_move

    candidates = []
    keys = set()
    shared = np.sort(rng.choice(len(base), 128, replace=False))
    signs = rng_pattern.choice([-1, 1], len(shared))
    main = model.values
    for i in range(count):
        if i % 3 == 1:
            pattern = signs * np.fromiter(((-1)**(((i // 3) & j).bit_count()) for j in range(len(shared))), dtype=int)
            axes, codes = bounded_move(base, shared, pattern * rng.integers(1, 5, len(shared)), 16)
        elif i % 3 == 2:
            sampled = np.sort(rng.choice(len(base), 512, replace=False))
            rows = main[sampled]
            proposal = np.argmin(rows, axis=1)
            improvement = rows[np.arange(len(sampled)), proposal] - rows[np.arange(len(sampled)), base[sampled]]
            order = np.argsort(improvement, kind="stable")[:128]
            valid = improvement[order] < 0
            axes, codes = sampled[order[valid]], proposal[order[valid]].astype(np.int8)
        else:
            axes, codes = move(base, rng, 128)
        key = (tuple(axes), tuple(codes))
        while not len(axes) or key in keys:
            axes, codes = move(base, rng, 128)
            key = (tuple(axes), tuple(codes))
        keys.add(key)
        candidates.append((axes, codes.astype(np.int8)))
    return candidates


def live(config, ref, learning, scales, seed, dataset, smoke, pilot, out):
    import torch
    from experiments.E505 import run as legacy
    from landscape.learning import datasets_for

    samples = datasets_for(dataset, learning, ref)
    tokens = samples["train"]
    torch.manual_seed(seed)
    initial = legacy.old.Decoder(**ref["model"])
    rng_batches = np.random.default_rng(seed + 51740)
    step_count = 2 if smoke else config["steps"] // 4 if pilot else config["steps"]
    batches = [tokens[rng_batches.choice(len(tokens), learning["batch_size"], replace=False)] for _ in range(step_count)]
    results = []
    for pool_count, calls in [[32, 4]] if smoke else config["candidate_budgets"]:
        for policy, factor in policy_conditions(config, pilot):
            _, integer, _ = legacy.build_arm("rbf", initial, scales, {}, learning, ref)
            state = legacy.MutableCodes(integer)
            model = JointSurface(len(state.current))
            steps = []
            choice_rng = np.random.default_rng(seed + 51741)
            start = perf_counter()
            for i, batch in enumerate(batches):
                base = state.current.astype(np.int8)
                with torch.no_grad():
                    baseline = float(legacy.old.token_loss(integer.model, batch))
                proposal_start = perf_counter()
                pool = candidate_pool(model, base, pool_count, np.random.default_rng([seed, i, pool_count]),
                                      np.random.default_rng([seed, i, 517]))
                energies = np.asarray([model.predict_delta(base, *move) for move in pool])
                selected = choose(energies, calls, policy, choice_rng, factor, config["exploration_fraction"])
                proposal_seconds = perf_counter() - proposal_start
                measured = []
                for j in selected:
                    axes, codes = pool[j]
                    value = state.evaluate(batch, (axes, codes)) - baseline
                    model.update(Observation(base, axes, codes, value))
                    measured.append((axes, codes, value))
                axes, codes, best = min(measured, key=lambda x: x[2])
                if best < 0:
                    state.set(axes, codes, accepted=True)
                steps.append({"step": i + 1, "baseline_nll": baseline, "best_delta": best, "accepted": best < 0,
                              "proposed_seconds": proposal_seconds, "temperature": temperature(energies, factor),
                              "query_axis_coverage": len(set(int(k) for a, _, _ in measured for k in a)),
                              "queried": [{"pool_index": int(j), "score": float(energies[j]), "axes": a.tolist(),
                                           "codes": q.tolist(), "delta": delta}
                                          for j, (a, q, delta) in zip(selected, measured, strict=True)]})
            elapsed = perf_counter() - start
            validation = legacy.old.metrics(integer.model, samples["validation"], learning["batch_size"])
            suffix = f"{dataset}-s{seed}-{pool_count}-{calls}-{policy}-{factor:g}"
            torch.save({"codes": integer.codes, "field": model.state_dict(), "choice_rng": choice_rng.bit_generator.state,
                        "forwards": step_count * (calls + 1)}, out / (suffix + ".pt"))
            results.append({"seed": seed, "dataset": dataset, "method": policy, "factor": factor, "pool": pool_count,
                            "queries_per_step": calls, "steps": steps, "forwards": step_count * (calls+1),
                            "state_bytes": model.bytes(), "seconds": elapsed, "validation": validation})
    return results


def live_fixed(config, ref, learning, scales, seed, dataset, smoke, pilot):
    import torch
    from experiments.E505 import run as legacy
    from experiments.E515.run import move
    from landscape.learning import datasets_for

    torch.manual_seed(seed)
    initial = legacy.old.Decoder(**ref["model"])
    _, integer, _ = legacy.build_arm("rbf", initial, scales, {}, learning, ref)
    state = legacy.MutableCodes(integer)
    base = state.current.astype(np.int8)
    model = JointSurface(len(base))
    data = datasets_for(dataset, learning, ref)["train"]
    batch = data[:learning["batch_size"]]
    rng = np.random.default_rng(seed + 51770)
    with torch.no_grad():
        anchor = float(legacy.old.token_loss(integer.model, batch))
    keys = set()
    for _ in range(config["initial_observations"]):
        axes, codes = move(base, rng, 128)
        keys.add((tuple(axes), tuple(codes)))
        observed = state.evaluate(batch, (axes, codes)) - anchor
        model.update(Observation(base, axes, codes, observed))
    results = []
    for size, budget in [[32, 4]] if smoke else config["candidate_budgets"]:
        pool = candidate_pool(model, base, size, rng, np.random.default_rng(seed + 51771))
        if not keys.isdisjoint((tuple(a), tuple(q)) for a, q in pool):
            raise ValueError("The fixed candidate pool overlaps disclosed observations")
        predicted = np.asarray([model.predict_delta(base, *candidate) for candidate in pool])
        measured = np.asarray([state.evaluate(batch, candidate) - anchor for candidate in pool])
        for policy, factor in policy_conditions(config, pilot):
            selected = choose(predicted, budget, policy, np.random.default_rng(seed + 51772),
                              factor, config["exploration_fraction"])
            results.append({"dataset": dataset, "seed": seed, "policy": policy, "factor": factor, "pool": size,
                            "query_budget": budget, "pool_diagnostic_forwards": size, "training_forwards": len(keys) + 1,
                            "best_delta": float(min(measured[selected])),
                            "within_pool_regret": float(min(measured[selected]) - measured.min()),
                            "selected_indices": selected.tolist(), "prediction": predicted.tolist(),
                            "measured_delta": measured.tolist()})
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--source", choices=["grid", "live", "all"], default="all")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--output-root", type=Path, default=ROOT / "runs")
    args = p.parse_args()
    config = json.loads((ROOT / "configs/experiments/E517.json").read_text())
    seeds = args.seeds or ([config["pilot_seed"]] if args.smoke or args.pilot else config["seeds"])
    field_plan = json.loads((ROOT / config["fields"]).read_text())
    ref = json.loads((ROOT / config["reference"]).read_text())
    learning = json.loads((ROOT / config["learning"]).read_text())
    now = datetime.now(timezone.utc)
    out = args.output_root / "E517" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out / "config.json", {"plan": config, "seeds": seeds, "pilot": args.pilot,
                                     "smoke": args.smoke, "source": args.source})
    meta = {"status": "running", "commit": subprocess.check_output(["git", "rev-parse", "HEAD"],cwd=ROOT,text=True).strip(),
            "device": "cpu", "numpy": np.__version__, "platform": platform.platform(), "started_at": now.isoformat()}
    write_json(out / "metadata.json", meta)
    rows = {"grid": [], "live": [], "live_fixed": []}
    try:
        if args.source in ("grid", "all"):
            dims = [2] if args.smoke else config["lattice_dimensions"]
            for seed, dim, regime in itertools.product(seeds, dims, ("strong", "nonlinear")):
                rows["grid"].extend(grid_case(config, field_plan, seed, dim, regime, args.smoke, args.pilot))
                write_json(out / "summary.json", rows)
                print(f"Completed grid {seed} {dim} {regime}", flush=True)
        if args.source in ("live", "all"):
            import torch
            from experiments.E505 import run as legacy

            torch.set_num_threads(ref["cpu_threads"])
            torch.set_float32_matmul_precision("highest")
            torch.manual_seed(0)
            scales = legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]), *learning["int4_bounds"]).scales
            for seed, dataset in itertools.product(seeds, ["D1"] if args.smoke else config["datasets"]):
                rows["live_fixed"].extend(live_fixed(config, ref, learning, scales, seed, dataset, args.smoke, args.pilot))
                rows["live"].extend(live(config, ref, learning, scales, seed, dataset, args.smoke, args.pilot, out))
                write_json(out / "summary.json", rows)
                print(f"Completed live {seed} {dataset}", flush=True)
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        meta.update(ended_at=datetime.now(timezone.utc).isoformat(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write_json(out / "metadata.json", meta)
    print(out.resolve())


if __name__ == "__main__":
    main()
