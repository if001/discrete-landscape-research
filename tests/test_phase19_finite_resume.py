from copy import deepcopy

import pytest
import torch

from experiments.E569.run import equal_tree
from lowbit_learning.discrete_rules import unpack_history
from lowbit_learning.lm.finite_learner import FiniteStateLearner


@pytest.mark.parametrize("rule", ["direction", "history"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_finite_state_replays_and_switch_preserves_history(rule, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    try:
        spec = dict(layers=1, width=16, ff_width=32, heads=2, context=8, vocab=32)
        settings = dict(rule=rule, vector_rate=.0003, minimum_code_rms=.0048,
                        finer_matrix_grid=True, counter_diagnostics=True,
                        matrix_pulse=dict(width=16, epsilon=.0048, signal_scale_multiplier=1.))
        args = (spec, 5480, "D-counter-rms", .05, torch.device(device))
        continuous = FiniteStateLearner(*args, **settings)
        x = torch.arange(48).reshape(6,8) % 32
        y = x.roll(-1,1)
        for _ in range(4):
            loss, _ = continuous.step(x,y,48,2,.05)
            assert loss is not None
        saved = deepcopy(continuous.state())
        resumed = FiniteStateLearner(*args, **settings)
        resumed.restore(saved)
        before_histories = {k: unpack_history(v)[1] for k,v in saved["counters"].items()
                            if k in continuous.tensor_bounds} if rule == "history" else {}
        for learner in (continuous, resumed):
            learner.switch_matrix_pulse(4, reset=True)
            for name, history in before_histories.items():
                c, h = unpack_history(learner.codes.counters[name])
                assert not c.any() and torch.equal(h, history)
            for _ in range(4):
                loss, _ = learner.step(x,y,48,2,.2)
                assert loss is not None
        assert equal_tree(continuous.state(), resumed.state())
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
