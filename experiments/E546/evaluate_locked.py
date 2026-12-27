"""Evaluate the two declared checkpoints using a common reserved test set."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E513.run import ngram
from experiments.E525.verify import pair_following
from experiments.E533.run import engine, evaluate
from experiments.E544.run import PackedStudy
from experiments.E546.reserve import reserve
from experiments.E546.run import configuration
from experiments.E546.train import ROOT, digest, rates_for


@torch.no_grad()
def evaluate_test(model, task, data, tags, batch_size, pairs):
    test = evaluate(model, data["test"], batch_size, None if tags is None else tags["test"])
    if tags is None:
        return test
    low, high = (4, 8) if task == "D3" else (0, 8)
    test["pairs"] = pair_following(model.logits, pairs, (low, high), batch_size)
    scores = torch.cat([model.logits(batch[:, :-1])[:, :, low:high].argmax(-1) + low
                        for batch in data["test"].split(batch_size)])
    long = torch.from_numpy(tags["test"][:, 1:, 0] >= 4)
    test["target_subset_long_accuracy"] = float((scores[long] == data["test"][:, 1:][long]).float().mean())
    return test


def score(rows, plan):
    gates = plan["criteria"]
    indexed = {(r["task"], r["method"], r["seed"]): r["test"] for r in rows}
    relative = {}
    for baseline in ("D-counter", "R0"):
        for variant in plan["methods"]:
            tasks = defaultdict(list)
            for (task, method, seed), value in indexed.items():
                if method != variant:
                    continue
                ref = indexed[task, baseline, seed]
                row = {"seed": seed, "passed": False}
                if value is not None and ref is not None:
                    delta = value["nll"] - ref["nll"]
                    row["nll_gap"] = delta
                    passed = delta <= gates["max_nll_increase"]
                    if task in ("D3", "D4"):
                        long = value["context"]["distance_ge_4"]["accuracy"]
                        long_ref = ref["context"]["distance_ge_4"]["accuracy"]
                        pairs = value["pairs"]["both_correct_rate"]
                        pair_ref = ref["pairs"]["both_correct_rate"]
                        passed = (passed and long >= long_ref - gates["max_distance_deficit"] and
                                  pairs >= pair_ref - gates["max_pair_deficit"])
                        row |= {"long_gap": long-long_ref, "pair_gap": pairs-pair_ref,
                                "absolute_long_met": long >= gates["absolute_long_accuracy"]}
                    row["passed"] = passed
                tasks[task].append(row)
            relative[f"{variant}/{baseline}"] = {task: {"seeds": cases,
                "passes": sum(row["passed"] for row in cases),
                "supported": sum(row["passed"] for row in cases) >= gates["min_passing_seeds"]}
                for task, cases in tasks.items()}
    return relative


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    lock = json.loads(args.lock.read_text())
    cfg = configuration("R0")
    plan = cfg["counter_study"]
    identity = digest(ROOT / "configs/experiments/E546.json")
    if lock["smoke"] or lock["config_sha256"] != identity or set(lock["receipts"]) != set(plan["tasks"]):
        raise ValueError("Confirm all declared tasks with the same locked config before using test")
    torch.set_num_threads(cfg["plan"]["threads"])
    torch.set_float32_matmul_precision("highest")
    batch = cfg["learning"]["batch_size"]
    tests, audits = [], {}
    for task in plan["tasks"]:
        receipt = lock["receipts"][task]
        archive = Path(receipt["path"])
        if digest(archive) != receipt["sha256"]:
            raise ValueError(f"Invalid archive receipt: {archive}")
        data, tags, pairs, audit = reserve(task, cfg)
        if task in plan["locked_reserve_sha256"] and audit["sha256"] != plan["locked_reserve_sha256"][task]:
            raise ValueError(f"Reserved test data differ for {task}")
        if tags is not None:
            audit["ngram2"] = ngram(data["train"].numpy(), data["test"].numpy(), tags["test"], 2,
                                   cfg["ref"]["model"]["vocab"])
        audits[task] = audit
        with ZipFile(archive) as saved:
            summary = json.loads(saved.read("screen.json"))
            if summary["config_sha256"] != identity or summary["task"] != task or summary["smoke"]:
                raise ValueError(f"Archive does not match task and configuration: {archive}")
            expected = {(name, seed) for name in rates_for(plan, task) for seed in plan["confirmation_seeds"]}
            observed = {(r["method"], r["seed"]) for r in summary["rows"]}
            if expected != observed or len(expected) != len(summary["rows"]):
                raise ValueError(f"Incomplete or duplicate independent conditions for {task}")
            for row in summary["rows"]:
                name, seed = row["method"], row["seed"]
                entry = {"task": task, "method": name, "seed": seed, "run_id": row["run_id"],
                         "curve": row["curve"], "memory": row["memory"], "failure": row["failure"],
                         "rss": row["peak_rss_kib"], "test": None}
                tests.append(entry)
                if row["failure"] is not None:
                    continue
                if row["step"] != plan["confirmation_steps"] or row["lr"] != rates_for(plan, task)[name]:
                    raise ValueError(f"Independent settings differ for {row['run_id']}")
                model = engine(name, configuration(name), seed, row["lr"], dict.fromkeys(plan["methods"], PackedStudy))
                for file, field in (("checkpoint.pt", "test"), ("validation-best.pt", "test_at_validation_best")):
                    checkpoint = torch.load(io.BytesIO(saved.read(row["run_id"] + "/" + file)),
                                            weights_only=False, map_location="cpu")
                    model.load_state_dict(checkpoint["model"])
                    expected_val = row["curve"][-1]["nll"] if field == "test" else checkpoint["validation_nll"]
                    result = evaluate(model, data["validation"], batch, None if tags is None else tags["validation"])
                    if abs(result["nll"] - expected_val) > 2e-6:
                        raise ValueError(f"Validation replay failed for {row['run_id']} / {file}")
                    entry[field] = evaluate_test(model, task, data, tags, batch, pairs)
                    if field != "test":
                        entry["validation_best_step"] = checkpoint["step"]
    with args.output.open("x") as output:
        json.dump({"revision": identity, "training_manifest_sha256": digest(args.lock), "reserve": audits,
                   "rows": tests, "criteria": score(tests, plan)}, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
