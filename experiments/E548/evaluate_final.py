"""Measure the held-out test split after E548 training and selection are frozen."""

import argparse
import json
from pathlib import Path

import torch

from lowbit_learning.lm.data import Packs, sha256
from lowbit_learning.lm.learning import Learner
from lowbit_learning.lm.runner import evaluate, write_json

from .compare import ROOT, collect, main_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/experiments/E548.json").read_text())
    results = collect(args.results, "main", args.gpu)
    main_summary(config, results)

    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.get_device_name(device) != args.gpu:
        raise ValueError("Use the comparison GPU for the held-out evaluation")
    torch.backends.cuda.matmul.allow_tf32 = config["train"]["allow_tf32"] and device.type == "cuda"
    packs = Packs(args.dataset)
    if sha256(args.dataset / "test.bin") != packs.manifest["files"]["test.bin"]:
        raise ValueError("Held-out test checksum differs from manifest")
    rows = packs.split("test")
    for (method, seed, rate), data in sorted(results.items()):
        result, metadata = data["metrics"], data["metadata"]
        if packs.identity != metadata["training_identity"]["dataset_sha256"]:
            raise ValueError("Held-out dataset differs from the dataset pinned by the run")
        checkpoint = Path(result["final_checkpoint"])
        recorded = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if recorded["identity"] != metadata["training_identity"] or recorded["tokens"] != result["tokens"]:
            raise ValueError("Checkpoint differs from the final training record")
        path = args.results / result["run_id"] / "heldout-test.json"
        if path.exists():
            continue
        learner = Learner(config["model"], seed, method, rate, device)
        learner.restore(recorded["learner"])
        test = evaluate(learner, rows, packs.manifest["eos"], config["train"]["microbatch_sequences"])
        write_json(path, {"run_id": result["run_id"], "checkpoint": str(checkpoint), "gpu": args.gpu,
                          "dataset_sha256": packs.identity, "training_tokens": result["tokens"], **test})
        print(json.dumps({"run_id": result["run_id"], **test}), flush=True)


if __name__ == "__main__":
    main()
