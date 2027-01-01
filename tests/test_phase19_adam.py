import torch

from lowbit_learning.lm.adam_signal import adamw_displacement
from lowbit_learning.state_transition import transition


def test_adamw_proposals_match_torch_with_warmup_and_decay():
    parameter = torch.nn.Parameter(torch.tensor([-.8, .3, .4], dtype=torch.float64))
    hypothesis = parameter.detach().clone()
    first = torch.zeros_like(hypothesis)
    second = torch.zeros_like(hypothesis)
    optimizer = torch.optim.AdamW([parameter], lr=.0003, weight_decay=.01)
    for step in range(1, 14):
        grad = torch.tensor([.1, -.2, 0.], dtype=parameter.dtype) * (-1)**step * step
        lr = .0003 * min(1., step/8)
        optimizer.param_groups[0]["lr"] = lr
        parameter.grad = grad
        optimizer.step()
        hypothesis += adamw_displacement(hypothesis, grad, first, second, lr, step)
        torch.testing.assert_close(hypothesis, parameter, atol=1e-13, rtol=1e-13)


def test_sr_and_counter_match_expected_virtual_displacement_away_from_edges():
    gen = torch.Generator().manual_seed(800)
    q = torch.full((24000,), -12, dtype=torch.int8)
    for move in (-2.25, 2.25):
        target = torch.full_like(q, move, dtype=torch.float64)
        sr = transition(q, target, gen, (-128, 112))
        counter = torch.zeros_like(q)
        result = transition(q, target/4, gen, (-128, 112), "counter", counter, 4, width=16)
        assert abs(((sr-q).double().mean().item()) - move) < .02
        assert abs(((result-q).double()+4*counter.double()).mean().item() - move) < .05
        assert not (transition(q.fill_(112), target.abs(), gen, (-128,112)) != 112).any()
        q.fill_(-12)
