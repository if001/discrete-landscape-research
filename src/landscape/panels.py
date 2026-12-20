import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from landscape.baseline import Decoder, DiscreteWeights, evaluate, periodic_data
from landscape.paired import shuffle_targets


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def three_codes(anchor, bounds):
    """Use both extremes and the reference weight, with distinct states at a boundary."""
    lower, upper = bounds
    if not lower <= anchor <= upper or upper - lower < 2:
        raise ValueError("Three states require a valid anchor and at least three codes")
    middle = anchor if lower < anchor < upper else (lower + upper) // 2
    return (lower, middle, upper)


def nested_grid(grid, states, anchors, dimension):
    if not 1 <= dimension <= grid.ndim or grid.ndim != len(anchors) or grid.ndim != len(states):
        raise ValueError("Invalid nested slice")
    index = (slice(None),) * dimension + tuple(
        list(axis).index(code) for axis, code in zip(states[dimension:], anchors[dimension:], strict=True)
    )
    return grid[index]


class ReferencePanels:
    """Matched E105 reference weights and E202 evaluation shards."""

    def __init__(self, root, config, archive_path, seed0_directory):
        ref = json.loads((root / "configs/experiments/E000.json").read_bytes())
        self.ref = ref
        self.config = config
        source = archive_path.read_bytes()
        if sha256(source) != config["checkpoint_archive_sha256"]:
            raise ValueError("E105 archive SHA-256 mismatch")
        self.archive = zipfile.ZipFile(io.BytesIO(source))
        self.prefix = config["checkpoint_run"]
        self.manifest = json.loads(self.archive.read(f"{self.prefix}/summary.json"))["seeds"]
        self.scales = json.loads(self.archive.read(f"{self.prefix}/observation-setup.json"))["int4_scales"]
        self.seed0 = seed0_directory
        torch.set_num_threads(ref["cpu_threads"])
        torch.set_float32_matmul_precision("highest")
        model_cfg = ref["model"]
        self.model = Decoder(**model_cfg).to(dtype=torch.float32)
        train = periodic_data(ref["data"]["train"], model_cfg["context"], model_cfg["vocab"], ref["seed"] + 1)
        rng = torch.Generator().manual_seed(ref["seed"] + 4)
        self.indices = torch.randperm(len(train), generator=rng)[:ref["data"]["observation"]]
        ordered = train[self.indices]
        other = shuffle_targets(ordered, config["shuffle_seed"])
        self.datasets = {"d1": ordered.chunk(2), "d0_control": other.chunk(2)}
        self.discrete = None
        self.saved = None
        self.forward_calls = 0
        self.tokens = 0

    def load(self, seed, step):
        if seed == 0:
            payload = (self.seed0 / f"step-{step}.pt").read_bytes()
        else:
            payload = self.archive.read(f"{self.prefix}/seed-{seed}/checkpoints/step-{step}.pt")
        digest = sha256(payload)
        if digest != self.manifest[str(seed)][str(step)]["checkpoint_sha256"]:
            raise ValueError("Checkpoint SHA-256 differs from E105")
        self.saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if self.saved["step"] != step:
            raise ValueError("Checkpoint iteration mismatch")
        self.model.load_state_dict(self.saved["model"])
        self.discrete = DiscreteWeights(self.model, *self.config["codes"], scales=self.scales)
        return digest

    def anchor(self, axes):
        return tuple(int(self.discrete.codes[name][index].item()) for name, index in axes)

    def loss(self, dataset, axes, codes):
        changes = [(name, index, int(code)) for (name, index), code in zip(axes, codes, strict=True)]
        with self.discrete.applied(changes):
            shards = self.datasets[dataset]
            losses = [evaluate(self.model, shard, self.ref["batch_size"]) for shard in shards]
        self.forward_calls += len(shards)
        self.tokens += sum(len(shard) for shard in shards) * self.ref["model"]["context"]
        return float(np.mean(losses))

    def assert_restored(self):
        for name, data in self.model.state_dict().items():
            if not torch.equal(data, self.saved["model"][name]):
                raise RuntimeError(f"Evaluation changed the reference state: {name}")
