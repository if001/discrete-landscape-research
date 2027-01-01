import torch

from lowbit_learning.lm.learning import Learner
from lowbit_learning.state_transition import transition


def test_virtual_displacement_and_immediate_pulse():
    for width, threshold in ((16, 4), (8, 2), (4, 1)):
        q = torch.zeros(1, dtype=torch.int8)
        c = torch.zeros_like(q)
        generator = torch.Generator().manual_seed(5480)
        for expected in range(1, 5):
            q = transition(q, torch.ones(1), generator, (-128, 112), "counter",
                           c, threshold=threshold, width=width)
            assert q.item() + width * c.item() / threshold == 4 * expected
            if threshold == 1:
                assert c.item() == 0 and q.item() == width * expected


def test_matrix_threshold_does_not_change_bias_and_norm_thresholds():
    model = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
    settings = dict(width=4, threshold=1, epsilon=.0048, signal_scale_multiplier=1.)
    learner = Learner(model, 5480, "D-counter-rms", .05, torch.device("cpu"),
                      finer_matrix_grid=True, minimum_code_rms=.0048, matrix_pulse=settings,
                      counter_diagnostics=True)
    weights = learner.discrete_weights(gradients=True)
    for name, value in weights.items():
        learner.codes.q[name].zero_()
        value.grad = -torch.ones_like(value)
        learner.codes.counters[name] = torch.zeros_like(learner.codes.q[name])
    # Check exact dispatch independently of random evidence in the real transition.
    from unittest.mock import patch
    with patch("lowbit_learning.lm.learning.transition", wraps=transition) as inspect:
        diagnostics = learner.discrete_step(weights, .05, diagnostic=True)
    for name, call in zip(weights, inspect.call_args_list, strict=True):
        expected = 1 if name in learner.tensor_bounds else 4
        assert call.args[6] == expected
    assert diagnostics["embedding.weight"]["sample_completed_waits"] >= 0
