"""Read packed token sequences and replay the exact seeded presentation order."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Packs:
    def __init__(self, path):
        self.path = path
        manifest = path / "manifest.json"
        self.manifest = json.loads(manifest.read_text())
        self.identity = sha256(manifest)

    def split(self, name):
        shape = (self.manifest["splits"][name]["sequences"], self.manifest["context"] + 1)
        return np.memmap(self.path / (name + ".bin"), mode="r", dtype="<u2", shape=shape)


class BatchStream:
    def __init__(self, rows, seed, position=0):
        self.rows, self.seed, self.position = rows, seed, position
        self.epoch, self.order = -1, None

    def take(self, batch):
        chunks = []
        remaining = batch
        size = len(self.rows)
        while remaining:
            epoch, offset = divmod(self.position, size)
            if epoch != self.epoch:
                self.order = np.random.default_rng([self.seed, epoch]).permutation(size)
                self.epoch = epoch
            count = min(remaining, size - offset)
            chunks.append(self.rows[self.order[offset:offset + count]])
            self.position += count
            remaining -= count
        return np.concatenate(chunks, axis=0)


def batch_data(rows, eos):
    values = torch.from_numpy(np.array(rows, dtype=np.int64, copy=True))
    tokens = values[:, :-1].contiguous()
    labels = values[:, 1:].contiguous()
    labels = labels.masked_fill(tokens == eos, -100)
    return tokens, labels, int((labels != -100).sum())
