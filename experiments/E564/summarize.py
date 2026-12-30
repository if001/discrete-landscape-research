"""Collect both confirmation seeds and optionally evaluate frozen auxiliary slices."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E554.evaluate_fixed import token_counts, validation_slices
from experiments.E564.gate import decision, judge
from experiments.E564.train import ROOT, training_config
from lowbit_learning.lm.data import Packs, sha256
from lowbit_learning.lm.learning import Learner
from lowbit_learning.lm.runner import evaluate, write_json


def rows_at_budget(runs):
    plan, config, _, chosen = training_config(runs)
    seed0, seed1 = plan["seeds"]
    rows = {seed0: {"candidate": Path(chosen["run"])}, seed1: {}}
    for seed, references in plan["references"].items():
        rows[int(seed)].update({arm: runs / folder for arm, folder in references.items()})
    for path in sorted((runs / "E564").glob("*-main-*/done.json")):
        entry = read(path.parent / "config.json")
        case = entry["config"].get("phase15_confirmation")
        if entry["stage"] != "main" or case is None or case["plan"] != plan:
            continue
        rows[entry["training_identity"]["seed"]][case["arm"]] = path.parent
    checked, judgments = {}, {}
    for seed, arms in rows.items():
        if set(arms) != {"candidate", "qat", "int4", "adamw"}:
            raise ValueError(f"Missing {seed} results for E564: {sorted(arms)}")
        checked[seed] = {}
        aligned = None
        for arm, folder in arms.items():
            metadata = read(folder / "config.json")
            done = read(folder / "done.json")
            identity = metadata["training_identity"]
            if (identity["seed"], identity["dataset_sha256"], identity["batch"], identity["microbatch"]) != (
                    seed, plan["dataset_sha256"], 12, 4):
                raise ValueError(f"{arm} has the wrong training identity")
            if identity["model"] != config["model"] or identity["warmup"] != config["train"]["warmup_updates"]:
                raise ValueError(f"{arm} does not match the frozen model or warmup")
            if arm == "qat" and (identity["method"] != "R1" or identity["rate"] != plan["qat_rate"]
                                 or identity.get("matrix_grid") != [-128, 112]):
                raise ValueError("QAT grid or rate differs from the frozen comparison")
            curve = [p for p in done["curve"] if p["tokens"] < plan["main_tokens"] + 6144]
            positions = [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in curve]
            if aligned is None:
                aligned = positions
            if positions != aligned or curve[-1]["tokens"] < plan["main_tokens"]:
                raise ValueError(f"{arm} is missing aligned validation budgets")
            if done["tokens"] != curve[-1]["tokens"]:
                raise ValueError(f"{arm} must supply the matched final checkpoint")
            checked[seed][arm] = {"run": str(folder), "metadata": metadata, "done": done,
                                  "progress": read(folder / "progress.json"), "curve": curve}
        points = [plan["main_tokens"] // 2, plan["main_tokens"]]
        selected = [[next(p for p in checked[seed][arm]["curve"] if t <= p["tokens"] < t + 6144)
                     for t in points] for arm in ("candidate", "int4", "adamw")]
        result = judge(*selected, plan["gate"])
        result["stable"] = selected[0][1]["nll"] <= selected[0][0]["nll"]
        judgments[seed] = result
    return plan, checked, judgments


def auxiliary(args, plan, cases, root):
    device = torch.device("cuda")
    controls = read(ROOT / "configs/experiments/E554.json")["auxiliary"]
    _, cfg, _, _ = training_config(args.drive / "runs")
    torch.backends.cuda.matmul.allow_tf32 = cfg["train"]["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = cfg["train"]["allow_tf32"]
    source = args.drive / "data" / cfg["data"]["version"]
    packs = Packs(stage_data(source, args.cache))
    if packs.identity != plan["dataset_sha256"]:
        raise ValueError("Auxiliary dataset differs from the frozen plan")
    counts = token_counts(packs)
    rare_cutoff = int(np.quantile(counts, controls["rare_type_quantile"], method="lower"))
    validation, eos = packs.split("validation"), packs.manifest["eos"]
    test = None
    if args.reuse_test:
        held = Packs(source)
        if held.identity != packs.identity or sha256(source / "test.bin") != held.manifest["files"]["test.bin"]:
            raise ValueError("Previously used test set differs from the manifest")
        test = held.split("test")
    write_json(root / "auxiliary-metadata.json", {"dataset": packs.identity, "rare_max_train_count": rare_cutoff,
        "train_tokens_counted": int(counts.sum()), "previously_referenced_test_used": test is not None,
        "gpu": torch.cuda.get_device_name(device), "settings": controls})
    for seed, arms in cases.items():
        for arm, row in arms.items():
            identity = row["metadata"]["training_identity"]
            checkpoint_path = row["done"]["final_checkpoint"]
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if saved["identity"] != identity or saved["tokens"] != row["curve"][-1]["tokens"]:
                raise ValueError(f"Checkpoint identity differs for {arm} seed {seed}")
            state = saved["learner"]
            learner = Learner(identity["model"], seed, identity["method"], identity["rate"], device,
                              minimum_code_rms=identity.get("minimum_code_rms"),
                              counter_diagnostics=identity.get("counter_diagnostics", False),
                              finer_matrix_grid="matrix_grid" in identity, matrix_pulse=state.get("matrix_pulse"))
            learner.restore(state)
            micro = identity["microbatch"]
            metrics = validation_slices(learner, validation, eos, micro, counts <= rare_cutoff,
                                        controls["context_endings"], controls["restricted_context"])
            if test is not None:
                metrics["e548_test_reused"] = evaluate(learner, test, eos, micro)
            write_json(root / f"{arm}-{seed}.json", {"metrics": metrics, "checkpoint": checkpoint_path})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--reuse-test", action="store_true")
    args = parser.parse_args()
    if args.reuse_test and args.cache is None:
        raise ValueError("Test reference is an option for the frozen auxiliary evaluation")
    runs = args.drive / "runs"
    plan, rows, judgments = rows_at_budget(runs)
    label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-confirmation-" + uuid4().hex[:8]
    out = runs / "E564" / label
    out.mkdir(parents=True, exist_ok=False)
    verdict = decision(list(judgments.values()), plan["gate"])
    write_json(out / "comparison.json", {"rows": rows, "judgments": judgments, "verdict": verdict})
    if args.cache is not None:
        auxiliary(args, plan, rows, out)
    write_json(out / "done.json", {"run_id": label, "verdict": verdict, "auxiliary": args.cache is not None})
    print(label, verdict, judgments, flush=True)


if __name__ == "__main__":
    main()
