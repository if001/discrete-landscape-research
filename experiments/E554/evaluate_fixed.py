"""Evaluate fixed checkpoints on the previously used E548 test and validation slices."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from lowbit_learning.lm.data import Packs, batch_data, sha256
from lowbit_learning.lm.learning import Learner
from lowbit_learning.lm.runner import evaluate, write_json

from .run import ROOT, conditions, gate, plan_and_config, result


def token_counts(packs):
    rows = packs.split("train")
    vocab, eos = packs.manifest["vocab"], packs.manifest["eos"]
    counts = np.zeros(vocab, dtype=np.int64)
    for start in range(0, len(rows), 4096):
        batch = rows[start:start + 4096]
        counts += np.bincount(batch[:, 1:][batch[:, :-1] != eos], minlength=vocab)
    return counts


def metric(total, count):
    average = float(total) / count
    return {"nll": average, "ppl": math.exp(average), "tokens": count}


@torch.no_grad()
def validation_slices(learner, rows, eos, microbatch, rare_ids, endings, limit):
    device = learner.device
    groups = torch.tensor(rare_ids, device=device)
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    counts = torch.zeros(3, device=device, dtype=torch.int64)
    weights = learner.codes.decode() if learner.codes is not None else None
    for start in range(0, len(rows), microbatch):
        x, y, _ = batch_data(rows[start:start + microbatch], eos)
        x, y = x.to(device), y.to(device)
        logits = learner.logits(x, weights)
        losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)
        valid = y >= 0
        rare = groups[y.clamp_min(0)] & valid
        common = valid & ~rare
        sums[0] += losses[rare].double().sum()
        sums[1] += losses[common].double().sum()
        counts[0] += rare.sum()
        counts[1] += common.sum()
        for end in endings:
            t = y[:, end - 1]
            mask = t >= 0
            limited = learner.logits(x[:, end-limit:end], weights, position_offset=end-limit)[:, -1]
            limited_nll = F.cross_entropy(limited, t, reduction="none")
            sums[2] += losses[:, end - 1][mask].double().sum()
            sums[3] += limited_nll[mask].double().sum()
            counts[2] += mask.sum()
    return {key: metric(sums[i], int(counts[j])) for key, i, j in (
        ("validation_rare", 0, 0), ("validation_other", 1, 1),
        ("context_full", 2, 2), ("context_limited", 3, 2))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args()
    plan = read(ROOT / "configs/experiments/E554.json")
    _, config, _ = plan_and_config()
    device = torch.device("cuda")
    if torch.cuda.get_device_name(device) != plan["gpu"]:
        raise ValueError("The evaluation GPU differs from the planned GPU")
    torch.backends.cuda.matmul.allow_tf32 = config["train"]["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = config["train"]["allow_tf32"]
    train_data = args.drive / "data" / config["data"]["version"]
    dataset = stage_data(train_data, args.cache)
    packs, heldout = Packs(dataset), Packs(train_data)
    if not (packs.identity == heldout.identity == plan["dataset_sha256"]):
        raise ValueError("Dataset manifests differ from the selected plan")
    if sha256(train_data / "test.bin") != heldout.manifest["files"]["test.bin"]:
        raise ValueError("Previously used E548 test hash differs from its manifest")

    cases = []
    stage = "diagnosis" if args.extend else "main"
    for method, seed, rate in conditions(plan):
        if args.extend and method == "R1":
            continue
        record, _ = result(args.drive / "runs", plan, method, seed, rate, stage)
        if record is None:
            raise ValueError(f"Missing frozen result for {method}/{seed}")
        cases.append(dict(method=method, seed=seed, rate=rate, **record))
    prior, final = (plan["main_tokens"], plan["extended_tokens"]) if args.extend else (
        plan["main_tokens"] // 2, plan["main_tokens"])
    decision = gate(plan, cases, prior, final)
    if not args.extend and {r["judgment"] for r in decision.values()} <= {"support", "provisional"} and any(
            r["judgment"] == "provisional" for r in decision.values()):
        raise ValueError("The planned validation extension is required before evaluation")

    wins = plan["auxiliary"]
    frequency = token_counts(packs)
    threshold = int(np.quantile(frequency, wins["rare_type_quantile"], method="lower"))
    validation, test = packs.split("validation"), heldout.split("test")
    microbatch = config["train"]["microbatch_sequences"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-fixed-evaluation-" + uuid4().hex[:8]
    out = args.drive / "runs/E554" / run_id
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "metadata.json", {"run_id": run_id, "dataset_sha256": packs.identity, "gpu": plan["gpu"],
        "test_previously_used_in_E548": True, "train_tokens_counted": int(frequency.sum()),
        "rare_type_max_count": threshold, "valid_context_endings": wins["context_endings"],
        "restricted_context": wins["restricted_context"]})
    for case in cases:
        if "failed" in case:
            continue
        method, seed, rate = (case[key] for key in ("method", "seed", "rate"))
        checkpoint = torch.load(case["final_checkpoint"], map_location="cpu", weights_only=True)
        identity = checkpoint["identity"]
        if not (identity["dataset_sha256"] == packs.identity and identity["method"] == method
                and identity["model"] == config["model"] and identity["seed"] == seed
                and identity["rate"] == rate and checkpoint["tokens"] == case["tokens"]):
            raise ValueError("Selected checkpoint does not match the frozen condition")
        learner = Learner(config["model"], seed, method, rate, device, minimum_code_rms=identity.get("minimum_code_rms"),
                          counter_diagnostics=identity.get("counter_diagnostics", False))
        learner.restore(checkpoint["learner"])
        scores = validation_slices(learner, validation, packs.manifest["eos"], microbatch, frequency <= threshold,
                                   wins["context_endings"], wins["restricted_context"])
        scores["e548_test_reused"] = evaluate(learner, test, packs.manifest["eos"], microbatch)
        record = {"method": method, "seed": seed, "run_id": case["run_id"], "checkpoint": case["final_checkpoint"],
                  "training_tokens": case["tokens"], **scores}
        write_json(out / f"{method}-{seed}.json", record)
        print(json.dumps(record), flush=True)
    write_json(out / "done.json", {"run_id": run_id, "comparison": args.extend and "32M" or "16M"})


if __name__ == "__main__":
    main()
