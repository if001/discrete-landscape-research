import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from experiments.E569.run import equal_tree
from lowbit_learning.lm.runner import execute


def test_resume_reconstructs_input_compute_and_stops_at_matched_update(tmp_path):
    dataset = tmp_path / "packs"
    dataset.mkdir()
    splits = {name: {"sequences": 6} for name in ("train", "validation")}
    manifest = {"vocab": 32, "context": 8, "eos": 1, "splits": splits}
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    rows = (np.arange(54).reshape(6, 9) % 30 + 2).astype("<u2")
    rows[:, 2] = 1
    for name in splits:
        rows.tofile(dataset / f"{name}.bin")
    cfg = {"model": dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32),
           "train": dict(batch_sequences=2, microbatch_sequences=1, allow_tf32=False,
                         warmup_updates=2, validation_tokens=[14], pilot_validation_tokens=[],
                         checkpoint_interval_tokens=14, diagnostic_updates=[]),
           "budget": {"main_tokens": 14}}

    def run(config, resume=None):
        return execute(config, "E577", dataset, tmp_path / "runs", "R0", 5480, .0003, "main", "cpu", resume)

    old = run(cfg) / "checkpoint-0000001.pt"
    cfg["train"].update(compute_accounting=True, single_data_pass=True)
    cfg["budget"].update(main_updates=3, main_tokens=100)
    resumed = run(cfg, old) / "checkpoint-0000003.pt"
    uninterrupted = run(cfg) / "checkpoint-0000003.pt"
    left, right = [torch.load(path, weights_only=True) for path in (resumed, uninterrupted)]
    assert left["tokens"] == 42 and left["compute"]["input_tokens"] == 48
    assert left["curve"][1]["compute"]["input_tokens"] == 16
    for key in ("learner", "cpu_rng", "step", "tokens", "position", "compute", "curve"):
        assert equal_tree(left[key], right[key]), key
    invalid = deepcopy(cfg)
    invalid["budget"]["main_updates"] = 4
    with pytest.raises(ValueError, match="repeat rows"):
        run(invalid, old)
