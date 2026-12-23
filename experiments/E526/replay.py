"""Restore the fixed E525 anchors and verify the full trace against the archive."""

import gzip
import io
import json

import numpy as np
import torch

from experiments.E505 import run as legacy


def source_states(archive, task, seed, method, wanted):
    suffix = f"/{task}/seed-{seed}/{method}/end-state.pt"
    member, = (name for name in archive.namelist() if name.endswith(suffix))
    root = member.split("/")[0]
    case = member.removesuffix("/end-state.pt")
    config = json.loads(archive.read(f"{root}/config.json"))
    scales, centers, bounds = (json.loads(archive.read(f"{root}/lattice.json"))[name]
                                for name in ("scales", "centers", "bounds"))
    learning, ref = config["learning"], config["reference"]
    torch.manual_seed(seed)
    initial = legacy.old.Decoder(**ref["model"])
    fixed = torch.load(io.BytesIO(archive.read(f"{root}/seed-{seed}-fixed.pt")), weights_only=True)
    initial.load_state_dict(fixed, strict=False)
    _, integer, _ = legacy.build_arm("rbf", initial, scales, centers, learning, ref)
    state = legacy.MutableCodes(integer)
    current = state.current.copy()
    states = {0: current.copy()}
    with archive.open(case + "/observations.jsonl.gz") as handle, gzip.GzipFile(fileobj=handle) as trace:
        for step, line in enumerate(trace, 1):
            row = json.loads(line)
            if row["step"] != step:
                raise ValueError("Nonconsecutive trace")
            if row["accepted_axes"]:
                winning = min(row["candidates"], key=lambda cand: cand["loss"])
                axes = np.asarray(winning["axes"], dtype=np.intp)
                if winning["axes"] != row["accepted_axes"] or winning["loss"] >= row["anchor"]:
                    raise ValueError("Inconsistent accepted move")
                if not np.array_equal(current[axes], winning["old_codes"]):
                    raise ValueError("Inconsistent source codes")
                current[axes] = winning["codes"]
            if step in wanted:
                states[step] = current.copy()
    end = torch.load(io.BytesIO(archive.read(member)), weights_only=True)["codes"]
    saved = np.concatenate([end[name].numpy().reshape(-1) for name in integer.names]).astype(np.int16) - bounds[0]
    if not np.array_equal(saved, current) or set(wanted) != states.keys():
        raise ValueError("E525 trajectory or checkpoint mismatch")
    results = json.loads(archive.read(f"{root}/summary.json"))["results"]
    result, = [row for row in results if (row["dataset"], row["seed"], row["method"]) == (task, seed, method)]
    matched = {row["method"]: next(v["nll"] for v in row["validation"] if v["forwards"] == 2520)
               for row in results if (row["dataset"], row["seed"]) == (task, seed)
               and row["method"] in ("orthogonal-256-8", "pool-gibbs", "pool-joint-gibbs",
                                     "compact-joint-gibbs", "compact-joint-uniform")}
    return state, states, result["locked_probe_indices"], matched, {"archive": archive.filename, "member": member}
