from unittest.mock import patch

import pytest
import torch

from experiments.E569.run import equal_tree
from lowbit_learning.lm.gradient_accumulator import AccumulatingLearner
from lowbit_learning.lm.memory_profile import ProfiledLearner


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_accumulation_storage_and_final_update(dtype):
    torch.set_num_threads(1)
    model = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
    pulse = dict(width=16, epsilon=.0048, signal_scale_multiplier=16.)
    options = dict(minimum_code_rms=.0048, finer_matrix_grid=True, matrix_pulse=pulse, samples=[1])
    args = model, 5480, "D-counter-rms", .05, torch.device("cpu")
    reference = ProfiledLearner(*args, profiling_mode="paired", **options)
    separated = AccumulatingLearner(*args, accumulation_dtype=dtype, **options)
    rows = torch.randint(0, 32, (6, 8))
    labels = torch.roll(rows, -1, dims=1)
    before = {name: value.clone() for name, value in separated.codes.q.items()}
    prefixes = []

    def capture(label, weights, live):
        if label in ("microbatch 1 backward", "microbatch 2 backward"):
            assert all(w.grad is None for w in weights.values())
            assert separated.accumulators.keys() == weights.keys()
            assert all(item.dtype == dtype for item in separated.accumulators.values())
            assert equal_tree(separated.codes.q, before)
            assert not separated.codes.counters
            prefixes.append(label)

    with patch.object(reference, "snapshot"), patch.object(separated, "snapshot", side_effect=capture):
        a, _ = reference.step(rows, labels, rows.numel(), 2, .05, True)
        b, _ = separated.step(rows, labels, rows.numel(), 2, .05, True)
    assert a == b and len(prefixes) == 2 and not separated.accumulators
    if dtype == torch.float32:
        assert reference.gradient_trace == separated.gradient_trace
        assert equal_tree(reference.state(), separated.state())
    else:
        measured = separated.sample_error[1].values()
        assert max(row["relative_l2"] for row in measured if row["relative_l2"] is not None) < .01


def test_nonfinite_final_gradient_aborts_bf16_update():
    model = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
    pulse = dict(width=16, epsilon=.0048, signal_scale_multiplier=16.)
    learner = AccumulatingLearner(model, 5480, "D-counter-rms", .05, torch.device("cpu"),
                                  minimum_code_rms=.0048, finer_matrix_grid=True, matrix_pulse=pulse,
                                  samples=[], accumulation_dtype=torch.bfloat16)
    rows = torch.arange(48).reshape(6, 8) % 32
    original_logits = learner.logits

    def nonfinite_backward(tokens, weights):
        logits = original_logits(tokens, weights)
        logits.register_hook(lambda grad: grad.fill_(torch.inf))
        return logits

    with patch.object(learner, "logits", side_effect=nonfinite_backward):
        loss, diagnostic = learner.step(rows, rows.roll(-1, 1), rows.numel(), 2, .05)
    assert loss is None and diagnostic == {}
    assert not learner.accumulators
