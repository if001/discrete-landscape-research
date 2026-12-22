"""Build fixed-model observation panels and reuse the E503 held-out contexts."""

import copy
import hashlib
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from experiments.E505 import run as legacy
from experiments.E514.run import difference, evaluate, field, metrics, predictions, write_json
from landscape.joint_surface import Observation
from landscape.learning import IntegerState, datasets_for


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_member(archive, steps, dataset, seed):
    for name in archive.namelist():
        if name.count("/") != 1 or not name.endswith("/config.json"):
            continue
        if json.loads(archive.read(name)).get("steps") != steps:
            continue
        prefix = name.split("/")[0] + f"/{dataset}/seed-{seed}/rbf/"
        if prefix + "selected.pt" in archive.namelist():
            return prefix
    raise ValueError(f"No E508 RBF checkpoint for {dataset}, seed {seed}, step {steps}")


def read_codes(archive, steps, dataset, seed):
    prefix = checkpoint_member(archive, steps, dataset, seed)
    checkpoint = archive.read(prefix + "selected.pt")
    expected = json.loads(archive.read(prefix + "result.json"))["checkpoint_sha256"]
    if hashlib.sha256(checkpoint).hexdigest() != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {prefix}")
    return torch.load(io.BytesIO(checkpoint), weights_only=True), prefix, expected


def replay_contexts(args, plan, out, summary):
    if digest(args.context_archive) != plan["e503_sha256"]:
        raise ValueError("E503 archive SHA-256 mismatch")
    with zipfile.ZipFile(args.context_archive) as archive:
        records = json.loads(archive.read(plan["e503_run"] + "/context-observations.json"))
    cases = {}
    for row in records:
        cases.setdefault(row["condition"], []).append(row)
    cases = dict(list(cases.items())[:1]) if args.smoke else cases
    for condition, rows in cases.items():
        setup = next(row for row in rows if "held_out" in row)
        codebook = np.asarray(setup["codes"], np.int8) + 8
        dim = len(codebook)
        base = codebook[:, 0]
        retained = {}
        for row in (row for row in rows if "points" in row):
            for point, loss in zip(row["points"], row["losses"], strict=True):
                retained[tuple(point)] = loss - setup["origin_loss"]
        held = np.asarray(setup["held_out"], dtype=np.intp)
        if any(tuple(row) in retained for row in held):
            raise ValueError("E503 observed and held-out positions overlap")
        train = codebook[np.arange(dim), np.asarray(list(retained), dtype=np.intp)]
        scores = np.asarray(list(retained.values()))
        held_codes = codebook[np.arange(dim), held]
        truth = np.asarray(setup["held_out_losses"]) - setup["origin_loss"]
        width = max(float(np.median(np.linalg.norm(train[:8].astype(float) - base, axis=1)) / 7.5), .1)
        for method in ("linear", "rbf", "pair", "joint", "mode8"):
            model = field(method, dim, plan, np.random.default_rng(51400), width)
            for point, value in zip(train, scores, strict=True):
                model.update(difference(base, point, value))
            estimate = predictions(model, base, held_codes)
            summary.append({"source": "E503", "condition": condition, "dimension": dim, "observations": len(train),
                            "method": method, "state_bytes": model.bytes(), "held_out": len(held),
                            **metrics(np.diff(estimate.reshape(-1, 2)).ravel(), np.diff(truth.reshape(-1, 2)).ravel())})
        write_json(out / "summary.json", summary)
    print(f"Completed E503 replay of {len(cases)} panels", flush=True)


def candidate(rng, base, axes, count, offsets):
    choice = rng.choice(axes, size=count, replace=False)
    result = base.copy()
    values = base[choice].astype(np.int16)
    steps = np.asarray(offsets)
    available = values[:, None] + steps
    available = np.where((available >= 0) & (available < 16), available, values[:, None])
    valid = available != values[:, None]
    columns = np.argmax(np.where(valid, rng.uniform(size=valid.shape), -1.), axis=1)
    result[choice] = available[np.arange(len(choice)), columns]
    return result


def sampled_panel(base, eligible, rng, observations, count, pair_count):
    dim = len(base)
    if dim == 4:
        count = min(count, 16)
    training_axes = eligible[:-max(1, len(eligible)//8)]
    unseen_axes = eligible[len(training_axes):]
    unseen_count = min(count, 5**min(len(unseen_axes), 3) - 1)
    seen_width = min(64, len(training_axes))
    occupied = {base.tobytes()}

    def distinct(draw, n, *, require_count=True):
        rows = []
        for _ in range(1000 * n):
            row = draw()
            if row.tobytes() not in occupied:
                occupied.add(row.tobytes())
                rows.append(row)
                if len(rows) == n:
                    return np.stack(rows)
        if require_count or not rows:
            raise ValueError(f"Could not reserve {n} distinct states in a {dim}-axis panel")
        return np.stack(rows)

    quartets = []
    for _ in range(pair_count):
        while True:
            origin = candidate(rng, base, eligible, min(4, len(eligible)), [-4, -2, 2, 4])
            axes = rng.choice(eligible, 2, replace=False)
            left = candidate(rng, origin, axes[:1], 1, [-4, 4])
            right = candidate(rng, origin, axes[1:], 1, [-4, 4])
            both = left.copy()
            both[axes[1]] = right[axes[1]]
            points = np.stack((origin, left, right, both))
            keys = {point.tobytes() for point in points}
            if len(keys) == 4 and occupied.isdisjoint(keys):
                occupied.update(keys)
                quartets.append(points)
                break

    groups = {
        "single": distinct(lambda: candidate(rng, base, training_axes, 1, [-4, -2, 2, 4]),
                           min(count, len(training_axes)), require_count=False),
        "multi": distinct(lambda: candidate(rng, base, training_axes, rng.integers(2, seen_width + 1), [-4, -2, 2, 4]),
                          count, require_count=False),
        "outside_direction": distinct(
            lambda: candidate(rng, base, training_axes, rng.integers(2, seen_width + 1), [-7, -5, 5, 7]),
            count, require_count=False),
        "new_axes": distinct(lambda: candidate(rng, base, unseen_axes, rng.integers(1, min(4, len(unseen_axes)) + 1),
                                               [-7, -5, -4, -2, 2, 4, 5, 7]), unseen_count, require_count=False),
    }
    training_offsets = [-6, -4, -3, -2, -1, 1, 2, 3, 4, 6]
    seen = distinct(lambda: candidate(rng, base, training_axes, rng.integers(2, seen_width + 1), training_offsets), observations)
    assert len(occupied) == 1 + 4 * pair_count + sum(map(len, groups.values())) + observations
    return seen, groups, np.stack(quartets)


def model_panel(state, batch, dim, rng, plan, smoke):
    origin = state.current.astype(np.int8)
    relevant = np.sort(rng.choice(len(origin), dim, replace=False))
    base = origin[relevant]

    def measure(points):
        previous = np.asarray(state.current[relevant], dtype=np.int8)
        result = []
        for point in points:
            index = np.flatnonzero(previous != point)
            result.append(state.evaluate(batch, (relevant[index], point[index])))
        return np.asarray(result)

    count = 8 if smoke else 64 if dim <= 64 else max(plan["budgets"])
    seen, groups, quartets = sampled_panel(base, np.arange(dim), rng, count, 4 if smoke else 32, 2 if smoke else 12)
    anchor = measure(base[None, :])[0]
    observed = measure(seen) - anchor
    held = np.concatenate(list(groups.values()))
    group_names = np.repeat(list(groups), list(map(len, groups.values())))
    expected = measure(held) - anchor
    quartet_labels = measure(quartets.reshape(-1, dim)).reshape(-1, 4)
    starts = np.r_[0, state.integer.ends[:-1]]
    blocks = [np.flatnonzero((relevant >= start) & (relevant < stop)) for start, stop in zip(starts, state.integer.ends, strict=True)]
    return (base, seen, observed, held, expected, quartets, quartet_labels, None), relevant, group_names, [block for block in blocks if len(block)], anchor


def replay_interactions(args, plan, out, summary, ref, learning, scales):
    if digest(args.interaction_archive) != plan["e511_sha256"]:
        raise ValueError("E511 interaction archive SHA-256 mismatch")
    if digest(args.checkpoint_archive) != plan["e508_sha256"]:
        raise ValueError("E508 checkpoint archive SHA-256 mismatch")
    with zipfile.ZipFile(args.interaction_archive) as archive:
        records = json.loads(archive.read(plan["e511_run"] + "/interactions.json"))
    cases = {}
    for row in records:
        key = row["dataset"], row["seed"], row["stage"]
        cases.setdefault(key, []).append(row)
    for (dataset, seed, stage), rows in cases.items():
        torch.manual_seed(seed)
        reference = legacy.old.Decoder(**ref["model"])
        step = {"initial": 0, "middle": 512, "late": 2048}[stage]
        if step:
            with zipfile.ZipFile(args.checkpoint_archive) as archive:
                codes, prefix, sha = read_codes(archive, step, dataset, seed)
            integer = IntegerState(reference, codes, scales, learning["int4_bounds"])
        else:
            _, integer, _ = legacy.build_arm("rbf", reference, scales, {}, learning, ref)
            prefix, sha = None, None
        base = legacy.MutableCodes(integer).current.astype(np.int8)
        rng = np.random.default_rng([514, seed, step, int(dataset[-1])])
        disclosed = {}
        reserved = []
        hidden_keys = set()
        for index, row in enumerate(rng.permutation(rows)):
            axes = np.asarray(row["pair"], dtype=np.intp)
            codes = np.asarray(row["new"], dtype=np.int8)
            if not np.array_equal(base[axes], row["old"]):
                raise ValueError("E511 saved old codes differ from the recovered checkpoint")
            deltas = np.asarray([row["loss_i"], row["loss_j"], row["loss_both"]]) - row["anchor"]
            quartet = []
            for indices, values in ((axes[:1], codes[:1]), (axes[1:], codes[1:]), (axes, codes)):
                quartet.append(tuple(zip(map(int, indices), map(int, values), strict=True)))
            if index < 24:
                reserved.append((quartet, row["interaction"]))
                hidden_keys.update(quartet)
            else:
                disclosed.update(zip(quartet, deltas, strict=True))
        shared = set(disclosed) & hidden_keys
        for key in shared:
            del disclosed[key]

        def estimate(model, move):
            indices, values = zip(*move, strict=True)
            return model.predict_delta(base, np.asarray(indices), np.asarray(values, dtype=np.int8))

        for method in ("rbf", "pair", "joint", "mode8"):
            model = field(method, len(base), plan, np.random.default_rng(seed + 1001), 4 / 7.5)
            for move, delta in disclosed.items():
                indices, values = zip(*move, strict=True)
                model.update(Observation(base, np.asarray(indices), np.asarray(values, dtype=np.int8), float(delta)))
            predicted = np.array([estimate(model, moves[2]) - estimate(model, moves[0]) - estimate(model, moves[1])
                                  for moves, _ in reserved])
            true = np.asarray([label for _, label in reserved])
            summary.append({"source": "E511", "dataset": dataset, "seed": seed, "step": step, "method": method,
                            "checkpoint_member": prefix, "checkpoint_sha256": sha, "observations": len(disclosed),
                            "n_reserved": len(reserved), "diagnostic_forwards": 0, "state_bytes": model.bytes(),
                            "removed_repeated_states": len(shared), **metrics(predicted, true)})
        write_json(out / "summary.json", summary)
        print(f"Completed E511 replay {dataset} seed {seed} {stage}", flush=True)


def run_live(args, plan, out, summary):
    root = Path(__file__).resolve().parents[2]
    ref = json.loads((root / plan["reference"]).read_text())
    learning = json.loads((root / plan["learning"]).read_text())
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    if args.source == "contexts":
        replay_contexts(args, plan, out, summary)
        return
    torch.manual_seed(0)
    scales = legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]), *learning["int4_bounds"]).scales
    if args.source == "interactions":
        replay_interactions(args, plan, out, summary, ref, learning, scales)
        return
    datasets = {name: datasets_for(name, learning, ref) for name in args.datasets}
    panel_dir = out / "panels"
    panel_dir.mkdir()
    if not args.pilot and not args.smoke:
        actual = digest(args.checkpoint_archive)
        if actual != plan["e508_sha256"]:
            raise ValueError("E508 checkpoint archive SHA-256 mismatch")
    stages = (0,) if args.smoke or args.pilot else args.stages
    dimensions = [4, 69632] if args.smoke else args.dimensions or plan["model_dimensions"]
    methods = ["rbf", "pair", "joint", "mode8"] if args.smoke else plan["methods"] + ["mode-block8"]
    budgets = [8] if args.smoke else plan["budgets"]
    for seed, dataset, step in itertools.product(args.seeds, datasets, stages):
        torch.manual_seed(seed)
        reference = legacy.old.Decoder(**ref["model"])
        if step:
            with zipfile.ZipFile(args.checkpoint_archive) as archive:
                codes, prefix, sha = read_codes(archive, step, dataset, seed)
            integer = IntegerState(copy.deepcopy(reference), codes, scales, learning["int4_bounds"])
        else:
            _, integer, _ = legacy.build_arm("rbf", reference, scales, {}, learning, ref)
            prefix, sha = None, None
        state = legacy.MutableCodes(integer)
        train = datasets[dataset]["train"]
        indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(51421 + seed))[:plan["probe_size"]]
        batch = train[indices]
        for dim in dimensions:
            panel, axes, groups, blocks, anchor = model_panel(
                state, batch, dim, np.random.default_rng([seed, step, dim, int(dataset[-1])]), plan, args.smoke)
            base, seen, observed, held, expected, quartets, values, _ = panel
            forward = 1 + len(seen) + len(held) + 4 * len(quartets)
            key = f"{dataset}-s{seed}-step{step}-d{dim}"
            np.savez_compressed(panel_dir / (key + ".npz"), axes=axes, base=base, anchor_nll=anchor, probe=indices.numpy(),
                                seen=seen, observed_delta=observed, held=held, held_delta=expected,
                                groups=groups, quartets=quartets, quartet_nll=values)
            identity = {"source": "live", "seed": seed, "dimension": dim, "dataset": dataset, "step": step,
                        "checkpoint_member": prefix, "checkpoint_sha256": sha, "panel": key, "diagnostic_forwards": forward}
            evaluate(plan, panel, summary, identity, methods, budgets, seed + 1001, blocks=blocks, groups=groups)
            write_json(out / "summary.json", summary)
            print(f"Completed live {key} ({forward} Forward)", flush=True)
