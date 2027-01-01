"""Finite-state matrix transitions with explicit saturation semantics."""

import torch


def pack_history(counter, history):
    return (3 * (counter.to(torch.int16) + 4) + history.to(torch.int16) + 1).to(torch.int8)


def unpack_history(state):
    widened = state.to(torch.int16)
    return widened.div(3, rounding_mode="floor") - 4, widened.remainder(3) - 1


@torch.no_grad()
def finite_transition(code, state, evidence, width, bounds, rule, *, diagnostic=False):
    """Advance one int8 state per weight; only real moves change packed history."""
    low, high = bounds
    if rule == "direction":
        counter = state.to(torch.int16)
        history = None
    elif rule == "history":
        counter, history = unpack_history(state)
    else:
        raise ValueError("Unknown finite transition")
    opposite = (counter * evidence) < 0
    proposal = torch.where(opposite, evidence, counter + evidence) if rule == "direction" else counter + evidence
    direction = proposal.sign()
    threshold = 4 if history is None else torch.where(
        history == 0, 4, torch.where(history == direction, 3, 5))
    fire = proposal.abs() >= threshold
    raw = code.to(torch.int16) + width * (fire * direction)
    result = raw.clamp(low, high).to(code.dtype)
    pending = proposal.masked_fill(fire, 0)
    outward = ((code == low) & (pending < 0)) | ((code == high) & (pending > 0))
    pending.masked_fill_(outward, 0)
    moved = result != code
    measures = {}
    if diagnostic:
        measures = {"evidence_count": evidence.count_nonzero(),
                    "opposite_evidence": opposite.count_nonzero(),
                    "threshold_count": fire.count_nonzero(),
                    "boundary_discard_count": outward.count_nonzero(),
                    "pulse_clamp_count": ((raw < low) | (raw > high)).count_nonzero(),
                    "state_changed": (pending != counter).count_nonzero()}
    if history is None:
        state.copy_(pending)
    else:
        if diagnostic:
            measures["reversed_move_count"] = (moved & (history == -direction)).count_nonzero()
        history = torch.where(moved, direction, history)
        state.copy_(pack_history(pending, history))
    return result, measures
