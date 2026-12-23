"""Recover exact intermediate integer weights from Phase 7 transition traces."""

import gzip
import hashlib
import io
import json

import numpy as np
import torch

from experiments.E505 import run as legacy


def archive_digest(path):
    with path.open("rb") as archive:
        return hashlib.file_digest(archive, "sha256").hexdigest()


def checkpoint_states(source, dataset, seed, method, initial, scales, learning, ref, wanted):
    suffix = f"/{dataset}/seed-{seed}/{method}/end-state.pt"
    eligible = [name for name in source.namelist() if name.endswith(suffix)]
    configs = {name: json.loads(source.read(f"{name.split('/')[0]}/config.json")) for name in eligible}
    member, = [name for name, config in configs.items() if config["steps"] == 2048 and not config.get("affine", False)]
    case = member.removesuffix("/end-state.pt")
    root = member.split("/")[0]
    lattice = json.loads(source.read(f"{root}/lattice.json"))
    if lattice["scales"] != scales or lattice["bounds"] != learning["int4_bounds"]:
        raise ValueError("Phase 7 source has a different lattice")
    fixed = torch.load(io.BytesIO(source.read(f"{root}/seed-{seed}-fixed.pt")), weights_only=True)
    if any(not torch.equal(initial.get_parameter(name), tensor) for name, tensor in fixed.items()):
        raise ValueError("Phase 7 fixed parameters differ from the seeded initialization")
    _, integer, _ = legacy.build_arm("rbf", initial, scales, {}, learning, ref)
    state = legacy.MutableCodes(integer)
    snapshots = {}
    if 0 in wanted:
        snapshots[0] = {name: value.clone() for name, value in integer.codes.items()}
    with source.open(case+"/observations.jsonl.gz") as raw, gzip.GzipFile(fileobj=raw) as trace:
        for step, line in enumerate(trace, 1):
            row = json.loads(line)
            if row["step"] != step:
                raise ValueError("Phase 7 source step is discontinuous")
            if row["accepted_axes"]:
                winner = min(row["candidates"], key=lambda cand: cand["loss"])
                axes = np.asarray(winner["axes"], dtype=np.intp)
                if winner["axes"] != row["accepted_axes"] or winner["loss"] >= row["anchor"]:
                    raise ValueError("Phase 7 accepted candidate cannot be reconstructed")
                if not np.array_equal(state.current[axes], winner["old_codes"]):
                    raise ValueError("Phase 7 accepted codes disagree with prior state")
                state.set(axes, np.asarray(winner["codes"]), accepted=True)
            if step in wanted:
                snapshots[step] = {name: value.clone() for name, value in integer.codes.items()}
    saved = torch.load(io.BytesIO(source.read(member)), weights_only=True)["state"]
    if set(saved) != set(integer.codes) or any(not torch.equal(c, saved[n]) for n,c in integer.codes.items()):
        raise ValueError("Replayed end-state codes differ from the archived checkpoint")
    if set(snapshots) != set(wanted):
        raise ValueError("Requested checkpoint is missing in the source trace")
    return snapshots, {"run": root, "checkpoint": member, "final_step": step, "exact_end_codes": True}
