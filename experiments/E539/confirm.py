"""Locked confirmation. Training archives and one-time test results are separate."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, median, pstdev
import tempfile
from zipfile import ZipFile

import numpy as np
import torch

from run import methods
from experiments.E533.run import config, dataset_set, engine, evaluate
from experiments.E525.verify import locked_pairs, pair_following
from experiments.E513.run import ngram
from landscape.context_data import generate
from landscape.learning import datasets_for

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E533"))
from screen import REFERENCES, archive, trial, unique_run


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("D1", "D2", "D3", "D4")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def locked_json(path, contents):
    with path.open("x") as file:
        json.dump(contents, file, indent=2)


def rates_for(task, selected):
    related_task = "D1" if task in ("D1", "D2") else "D4"
    return {key: REFERENCES[key] for key in ("R0", "R1", "R2")} | {
        arm["method"]: arm["rates"][related_task] for arm in selected
    }


def train(args, gate, cfg):
    selected = gate["selected"]
    if not selected:
        raise ValueError("No method cleared screening")
    files = []
    with tempfile.TemporaryDirectory(prefix="phase10-confirm-") as base:
        for task in TASKS:
            times = None
            for mode in ("equal-data", "equal-time"):
                with tempfile.TemporaryDirectory(dir=base) as staging:
                    folder = Path(staging)
                    rows = []
                    for method, rate in rates_for(task, selected).items():
                        for seed in cfg["plan"]["confirmation_seeds"]:
                            rows.append(trial("E539", task, method, rate, seed, cfg["plan"]["confirmation_steps"],
                                              folder, times, modules=",".join(sorted({
                                                  arm["experiment"] for arm in selected if arm["experiment"] != "E537"
                                              }))))
                    if mode == "equal-data":
                        times = median(row["training_seconds"] for row in rows if row["method"] == "R0")
                    manifest = folder / "screen.json"
                    locked_json(manifest, {"rows": rows, "mode": mode, "task": task, "time": times})
                    receipt = archive(args.drive_runs / "E539" / f"E539-{task}-{mode}-{unique_run()}", folder, manifest)
                    files.append(receipt)
                    print(json.dumps(receipt), flush=True)
                    print(f"Completed {task} {mode}", flush=True)
    locked_json(args.output, {"archives": files, "gate_sha256": sha(args.gate)})


def reserve(task, cfg):
    old, tags = dataset_set(task, cfg["learning"], cfg["ref"])
    seed = cfg["plan"]["reserve_data_seed"]
    if task == "D1":
        return old, tags, "native_d1"
    if task == "D2":
        fresh = datasets_for(task, cfg["learning"] | {"data_seed": seed}, cfg["ref"])
        reserve_rows, reserve_tags = fresh["test"].numpy(), None
    else:
        ref = cfg["ref"]
        fresh = generate(task, ref["data"], ref["model"]["context"], seed)
        reserve_rows, reserve_tags = fresh["test"]
    known = {tuple(row) for part in old.values() for row in part.tolist()}
    keep = np.asarray([tuple(row) not in known for row in reserve_rows])
    if not keep.any():
        raise ValueError(f"Reserved test overlap for {task}")
    splits = old | {"test": torch.from_numpy(reserve_rows[keep])}
    identifiers = None if tags is None else tags | {"test": reserve_tags[keep]}
    return splits, identifiers, f"fresh_seed_{seed}_rows_{int(keep.sum())}"


def group_accuracy(model, data, tags, task, batch_size):
    tokens = data["test"]
    allowed = slice(4, 8) if task == "D3" else slice(0, 8)
    predictions = torch.cat([model(batch[:, :-1])[:, :, allowed].argmax(dim=-1) + allowed.start
                             for batch in tokens.split(batch_size)]).numpy()
    expected = tokens[:, 1:].numpy()
    return {str(value): float((predictions[positions] == expected[positions]).mean())
            for value in range(allowed.start, allowed.stop)
            if (positions := ((tags["test"][:, 1:, 0] >= 4) & (expected == value))).any()}


@torch.no_grad()
def test(args, gate, cfg):
    if args.output.exists():
        raise FileExistsError(args.output)
    validation = json.loads(args.validation.read_text())
    if validation["gate_sha256"] != sha(args.gate) or len(validation["archives"]) != 8:
        raise ValueError("Require the fully locked validation manifest before accessing test")
    implementations = methods(sorted({row["experiment"] for row in gate["selected"]
                                      if row["experiment"] != "E537"}))
    data = {task: reserve(task, cfg) for task in TASKS}
    pairs = {}
    short = {}
    for task in ("D3", "D4"):
        sets, tags, _ = data[task]
        pairs[task] = locked_pairs(task, sets, tags)
        short[task] = ngram(sets["train"].numpy(), sets["test"].numpy(), tags["test"], 2,
                            cfg["ref"]["model"]["vocab"])["distance_ge_4"]["accuracy"]
    results = []
    for receipt in validation["archives"]:
        path = Path(receipt["path"])
        if sha(path) != receipt["sha256"]:
            raise IOError(f"Invalid archive checksum: {path}")
        with ZipFile(path) as saved:
            summary = json.loads(saved.read("screen.json"))
            task, mode = summary["task"], summary["mode"]
            sets, tags, split = data[task]
            for row in summary["rows"]:
                if row.get("failure") is not None:
                    results.append({"task": task, "mode": mode, "method": row["method"], "seed": row["seed"],
                                    "run_id": row["run_id"], "test": None, "failure": row["failure"]})
                    continue
                model = engine(row["method"], cfg, row["seed"], row["lr"], implementations)
                checkpoint = torch.load(io.BytesIO(saved.read(row["run_id"] + "/checkpoint.pt")),
                                        weights_only=False, map_location="cpu")
                model.load_state_dict(checkpoint["model"])
                last = evaluate(model, sets["validation"], cfg["learning"]["batch_size"],
                                None if tags is None else tags["validation"])
                if abs(last["nll"] - row["curve"][-1]["nll"]) > 2e-6:
                    raise RuntimeError(f"Validation replay failed for {row['run_id']}")
                batch_size = cfg["learning"]["batch_size"]
                score = evaluate(model, sets["test"], batch_size, None if tags is None else tags["test"])
                if tags is not None:
                    bounds = (4, 8) if task == "D3" else (0, 8)
                    score["pairs"] = pair_following(model.logits, pairs[task], bounds, batch_size)
                    score["by_target_group"] = group_accuracy(model.logits, sets, tags, task, batch_size)
                results.append({"task": task, "mode": mode, "method": row["method"], "seed": row["seed"],
                                "split": split, "run_id": row["run_id"], "test": score,
                                "validation": row["curve"], "steps": row["step"],
                                "presented_tokens": row["presented_tokens"], "seconds": row["training_seconds"],
                                "packed": row["logical_bytes"], "actual": row["actual_bytes"],
                                "rss": row["peak_rss_kib"]})
    locked_json(args.output, {"short": short, "rows": results, "validation_sha256": sha(args.validation),
                              "criteria": assess(results, short, cfg["plan"])})


def assess(rows, short, plan):
    aim = plan["criteria"]
    matched = {(r["task"], r["method"], r["seed"]): r for r in rows if r["mode"] == "equal-time"}
    by_method = defaultdict(list)
    gap = aim["confirmation_max_nll_gap"]
    for (task, method, seed), row in matched.items():
        if method in ("R0", "R1", "R2"):
            continue
        base = matched[task, "R0", seed]
        if base["test"] is None:
            raise ValueError(f"FP32 reference diverged at {task}, seed {seed}")
        if row["test"] is None:
            by_method[method].append({"task": task, "seed": seed, "failure": row["failure"],
                                      "quality_pass": False})
            continue
        threshold = base["validation"][-1]["nll"] + gap
        moment = next((point["seconds"] for point in row["validation"] if point["nll"] <= threshold), None)
        anchor = next((point["seconds"] for point in base["validation"] if point["nll"] <= threshold), None)
        nll_delta = row["test"]["nll"] - base["test"]["nll"]
        context = row["test"].get("context", {}).get("distance_ge_4")
        base_context = base["test"].get("context", {}).get("distance_ge_4")
        distance = None
        if context:
            distance = context["accuracy"]
        long_pass = distance is None or (distance >= base_context["accuracy"] - aim["long_distance_points"] and
                                         distance >= short[task] + aim["long_distance_points"])
        by_method[method].append({"task": task, "seed": seed, "test_nll_gap": nll_delta, "long_acc": distance,
                                  "long_pass": long_pass, "target_seconds": moment, "r0_target_seconds": anchor,
                                  "quality_pass": nll_delta <= gap, "speed_pass": moment is not None and
                                  moment <= anchor * aim["maximum_time_ratio"],
                                  "packed_ratio": row["packed"]/base["packed"], "rss_ratio": row["rss"]/base["rss"],
                                  "train_tokens_per_second": row["presented_tokens"]/row["seconds"]})
    keys = ("test_nll_gap", "packed_ratio", "rss_ratio", "train_tokens_per_second")
    overall = {}
    for method, results in by_method.items():
        components = {}
        for task in TASKS:
            group = [row for row in results if row["task"] == task]
            completed = [row for row in group if "failure" not in row]
            components[task] = {
                "per_seed": group, "stats": {key: {"mean": mean(row[key] for row in completed),
                                                   "median": median(row[key] for row in completed),
                                                   "sd": pstdev(row[key] for row in completed)}
                                              for key in keys} if completed else {},
                "passes": sum(row["quality_pass"] and row["speed_pass"] and row["long_pass"] and
                              max(row["packed_ratio"], row["rss_ratio"]) <= aim["maximum_memory_ratio"]
                              for row in group),
            }
        overall[method] = components
    return overall


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "test"))
    p.add_argument("--gate", required=True, type=Path)
    p.add_argument("--validation", type=Path)
    p.add_argument("--drive-runs", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    cfg = config()
    torch.set_num_threads(cfg["plan"]["threads"])
    torch.set_float32_matmul_precision("highest")
    gate = json.loads(args.gate.read_text())
    lock = json.loads((ROOT / "configs/experiments/E539.json").read_text())
    if lock["screen_sha256"] != sha(args.gate) or lock["selected"] != gate["selected"]:
        raise ValueError("Drive screening result and Git's locked confirmation config do not match")
    if args.stage == "train":
        train(args, gate, cfg)
    else:
        test(args, gate, cfg)


if __name__ == "__main__":
    main()
