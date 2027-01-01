import pytest
import torch

from experiments.E569.run import equal_tree
from lowbit_learning.lm.finite_accumulator import FiniteAccumulation, FiniteOrdinary


@pytest.mark.parametrize("rule, vector_rate", [("direction", None), ("history", .0003)])
def test_finite_rule_streaming_fp32_matches_standard_update(rule, vector_rate):
    torch.set_num_threads(1)
    model = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
    args = model, 5480, "D-counter-rms", .05, torch.device("cpu")
    kw = dict(finer_matrix_grid=True, minimum_code_rms=.0048, rule=rule,
              matrix_pulse=dict(width=16, epsilon=.0048, signal_scale_multiplier=1.),
              samples=[], vector_rate=vector_rate, counter_diagnostics=True)
    a = FiniteOrdinary(*args, **kw)
    b = FiniteAccumulation(*args, **kw, accumulation_dtype=torch.float32)
    rows = torch.arange(48).reshape(6,8) % 32
    labels = rows.roll(-1,1)
    for _ in range(3):
        La, _ = a.step(rows, labels, 48, 2, .05)
        Lb, _ = b.step(rows, labels, 48, 2, .05)
        assert La == Lb
    assert equal_tree(a.state(), b.state())
