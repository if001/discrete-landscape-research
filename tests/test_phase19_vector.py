from copy import deepcopy

import torch

from experiments.E569.run import equal_tree
from lowbit_learning.lm.phase19 import MatchedDiscreteLearner


def test_hybrid_keeps_matrix_update_and_rng_when_given_the_same_gradient():
    torch.set_num_threads(1)
    spec = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
    settings = dict(minimum_code_rms=.0048, finer_matrix_grid=True, counter_diagnostics=True,
                    matrix_pulse=dict(width=16, epsilon=.0048, signal_scale_multiplier=1.))
    args = spec, 5480, "D-counter-rms", .05, torch.device("cpu")
    reference = MatchedDiscreteLearner(*args, **settings)
    hybrid = MatchedDiscreteLearner(*args, vector_rate=.0003, **settings)
    assert equal_tree(reference.discrete_weights(gradients=False), hybrid.discrete_weights(gradients=False))
    for learner in (reference, hybrid):
        weights = learner.discrete_weights(gradients=True)
        for w in weights.values():
            w.grad = torch.ones_like(w)
        learner.discrete_step(weights, .05, True)
    for name in reference.tensor_bounds:
        assert torch.equal(reference.codes.q[name], hybrid.codes.q[name])
        assert torch.equal(reference.codes.counters[name], hybrid.codes.counters[name])
        assert torch.equal(reference.generators[name].get_state(), hybrid.generators[name].get_state())
    assert all(name not in hybrid.codes.q and name not in hybrid.codes.counters
               for name in hybrid.master_weights)
    clone = MatchedDiscreteLearner(*args, vector_rate=.0003, **settings)
    clone.restore(deepcopy(hybrid.state()))
    assert equal_tree(hybrid.state(), clone.state())
