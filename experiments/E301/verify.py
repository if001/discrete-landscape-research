import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from run import ROOT, sha, write
from landscape.baseline import Decoder, DiscreteWeights, evaluate, periodic_data
from landscape.paired import shuffle_targets


def verify(args):
    config = json.loads((ROOT / "configs/experiments/E301.json").read_text())
    if args.overrides:
        config.update(json.loads(args.overrides.read_text()))
    reference = json.loads((ROOT / "configs/experiments/E000.json").read_text())
    sections = json.loads((ROOT / "configs/experiments/E202.json").read_text())["sections"]
    trace = args.run / "trajectories.npz"
    if (args.run / "live-verification.json").exists():
        raise FileExistsError("This run has already been verified")
    source = args.checkpoint_archive.read_bytes()
    if sha(source) != config["checkpoint_archive_sha256"]:
        raise ValueError("E105 checkpoint archive hash mismatch")
    meta = json.loads((args.run / "metadata.json").read_text())
    if meta["status"] != "completed" or meta["smoke"]:
        raise ValueError("Check a completed full E301 run")
    torch.set_num_threads(reference["cpu_threads"])
    model = Decoder(**reference["model"])
    data_config = reference["data"]
    context, vocab = (reference["model"][k] for k in ("context", "vocab"))
    seed = reference["seed"]
    train = periodic_data(data_config["train"], context, vocab, seed + 1)
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + 4))[:data_config["observation"]]
    d1 = train[indices]
    shuffle_seed = json.loads((ROOT / "configs/experiments/E105.json").read_text())["shuffle_seed"]
    datasets = {"d1": d1.chunk(2), "d0_control": shuffle_targets(d1, shuffle_seed).chunk(2)}
    queries = {}
    with np.load(trace) as traces:
        for method in config["methods"]:
            for surface, points, values in zip(
                traces["surface_keys"], traces[f"{method}_point"], traces[f"{method}_loss"], strict=True
            ):
                for budget in config["budgets"]:
                    pick = int(values[:budget].argmin())
                    key = str(surface), int(points[pick])
                    if key in queries and queries[key] != float(values[pick]):
                        raise RuntimeError("Repeated lookup disagrees across trajectories")
                    queries[key] = float(values[pick])
            if f"{method}_state_point" in traces:
                for surface, points, values, states, state_losses in zip(
                    traces["surface_keys"], traces[f"{method}_point"], traces[f"{method}_loss"],
                    traces[f"{method}_state_point"], traces[f"{method}_state_loss"], strict=True
                ):
                    for budget in config["budgets"]:
                        index = int(states[budget - 1])
                        matches = np.flatnonzero(points[:budget] == index)
                        if matches.size != 1 or values[matches[0]] != state_losses[budget - 1]:
                            raise RuntimeError("Accepted state was not evaluated at the recorded Loss")
                        key = str(surface), index
                        recorded = float(state_losses[budget - 1])
                        if key in queries and queries[key] != recorded:
                            raise RuntimeError("Accepted state disagrees with prior lookup")
                        queries[key] = recorded

    records = []
    prefix = config["checkpoint_run"]
    current = None
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        scales = json.loads(archive.read(f"{prefix}/observation-setup.json"))["int4_scales"]
        manifest = json.loads(archive.read(f"{prefix}/summary.json"))["seeds"]
        for (surface, index), recorded in sorted(queries.items()):
            seed_key, step_key, family, layer, dataset = surface.split("_", maxsplit=4)
            seed, step = int(seed_key[1:]), int(step_key[1:])
            if current != (seed, step):
                payload = archive.read(f"{prefix}/seed-{seed}/checkpoints/step-{step}.pt")
                if sha(payload) != manifest[str(seed)][str(step)]["checkpoint_sha256"]:
                    raise ValueError("Reference checkpoint hash mismatch")
                model.load_state_dict(torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)["model"])
                discrete = DiscreteWeights(model, -8, 7, scales=scales)
                current = seed, step
            axes = sections[f"{family}_{layer}"]
            codes = np.unravel_index(index, (16, 16))
            changes = [(name, tuple(coordinate), int(code) - 8)
                       for (name, coordinate), code in zip(axes, codes, strict=True)]
            with discrete.applied(changes):
                live = sum(evaluate(model, batch, reference["batch_size"]) for batch in datasets[dataset]) / 2
            delta = abs(live - recorded)
            if delta > config["live_atol"]:
                raise RuntimeError(f"Lookup and live Loss disagree: {surface}/{index}: {delta}")
            records.append({"surface": surface, "index": index, "lookup_loss": recorded, "forward_loss": live})
    return {"cases": len(records), "forward_calls": 2 * len(records),
            "evaluated_tokens": len(d1) * context * len(records),
            "maximum_absolute_difference": max(abs(r["lookup_loss"] - r["forward_loss"]) for r in records),
            "atol": config["live_atol"], "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint-archive", type=Path, required=True)
    parser.add_argument("--overrides", type=Path)
    args = parser.parse_args()
    write(args.run / "live-verification.json", verify(args))


if __name__ == "__main__":
    main()
