import torch

from experiments.E582.run import replay
from lowbit_learning.discrete_rules import finite_transition, pack_history, unpack_history


def test_pack_all_states_and_use_signed_code_without_overflow():
    counter, history = torch.meshgrid(torch.arange(-4,5), torch.arange(-1,2), indexing="ij")
    packed = pack_history(counter, history)
    assert packed.dtype == torch.int8 and packed.unique().numel() == 27
    c, h = unpack_history(packed)
    assert torch.equal(c, counter) and torch.equal(h, history)
    state = pack_history(torch.tensor([4, 2]), torch.tensor([-1, 1]))
    q = torch.tensor([112, 107], dtype=torch.int8)
    updated, _ = finite_transition(q, state, torch.ones_like(q), 16, (-128,112), "history", diagnostic=True)
    assert updated.tolist() == [112, 112]
    c, h = unpack_history(state)
    assert c.tolist() == [0,0] and h.tolist() == [-1,1]


def test_direction_resets_and_history_changes_only_after_a_move():
    seq = [1, 1, 1, -1, -1, -1, -1]
    assert replay(seq, "direction")[-1] == -16 and replay(seq, "p15")[-1] == 0
    history = replay([1]*7+[-1]*5, "history")
    assert history[3] == 16 and history[6] == 32
    assert history[10] == 32 and history[11] == 16
    assert replay([1,1]+[0]*50+[1,1], "direction")[-1] == 16
