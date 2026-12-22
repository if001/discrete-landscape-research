"""Replay saved checkpoints and reconcile training traces for E518/E519."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from experiments.E513.run import targeted
from landscape.learning import IntegerState, datasets_for
from landscape.panels import sha256


def verify_run(run):
    config = json.loads((run / "config.json").read_text())
    metadata = json.loads((run / "metadata.json").read_text())
    assert metadata["status"] == "completed", run
    ref = config["reference"]
    learning = config["learning"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    run_lattice = json.loads((run / "lattice.json").read_text())
    rows = json.loads((run / "summary.json").read_text())["results"]
    errors = []
    tokens_per_forward = learning["batch_size"] * ref["model"]["context"]
    splits = {}
    for row in rows:
        task, seed, method = row["dataset"], row["seed"], row["method"]
        directory = run / task / f"seed-{seed}" / method
        selected = directory / "selected.pt"
        assert sha256(selected.read_bytes()) == row["checkpoint_sha256"], selected
        torch.manual_seed(seed)
        initial = legacy.old.Decoder(**ref["model"])
        fixed = torch.load(run / f"seed-{seed}-fixed.pt", weights_only=True)
        initial.load_state_dict(fixed, strict=False)
        state = torch.load(selected, weights_only=True)
        if task not in splits:
            if task in ("D3", "D4"):
                with np.load(run / f"{task}-data.npz") as data:
                    splits[task] = {name: (torch.from_numpy(data[name+"_tokens"]), data[name+"_labels"])
                                    for name in ("validation", "test")}
            else:
                splits[task] = {key: (part, None) for key,part in datasets_for(task,learning,ref).items()}
        lattice = run_lattice
        if (directory / "lattice.json").is_file():
            lattice = json.loads((directory / "lattice.json").read_text())
        scales, bounds = lattice["scales"], lattice["bounds"]
        centers = lattice.get("centers", {})
        for key, expected in (("validation", row["selected"]), ("test", row["test"])):
            data, tags = splits[task][key]
            replay = legacy.assess_codes(method, initial, state, scales, centers, bounds, data, learning["batch_size"])
            errors.append(abs(replay["nll"] - expected["nll"]))
            assert errors[-1] < 1e-6, (selected,key,replay,expected)
            assert replay["accuracy"] == expected["accuracy"], (selected,key)
            if tags is not None:
                if method == "fp32":
                    model = legacy.old.Decoder(**ref["model"])
                    model.load_state_dict(state)
                else:
                    model = IntegerState(initial, state, scales, bounds, centers).model
                result = targeted(model, data, tags, learning["batch_size"])["distance_ge_4"]
                expected_group = row["context_metrics"][key]["distance_ge_4"]
                assert abs(result["nll"] - expected_group["nll"]) < 1e-6, (selected,key,result,expected_group)
                assert result["accuracy"] == expected_group["accuracy"], (selected,key)
        with gzip.open(directory/"observations.jsonl.gz", "rt") as trace:
            counters = {0: (0,0)}
            for step, line in enumerate(trace,1):
                observed = json.loads(line)
                previous = counters[step-1]
                counters[step] = previous[0]+observed["forwards"], previous[1]+observed["backwards"]
        assert counters[max(counters)] == (row["forwards"], row["backwards"]), (directory,counters[max(counters)])
        for entry in row["validation"]:
            total, backwards = counters[entry["step"]]
            assert entry.get("training_forwards",entry["forwards"]) == total and entry["backwards"] == backwards
            if "forward_tokens" in entry:
                assert entry["forward_tokens"] == total * tokens_per_forward
    return {"run":run.name,"cases":len(rows),"max_difference":max(errors,default=0.)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    for run in args.runs:
        print(json.dumps(verify_run(run)),flush=True)


if __name__=="__main__":
    main()
