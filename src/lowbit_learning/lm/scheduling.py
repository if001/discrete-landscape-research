"""A fixed cosine decay over effective prediction tokens."""

import math


def strength_at(tokens, initial, schedule):
    if schedule is None:
        return initial
    first = schedule["start_tokens"]
    last = schedule["end_tokens"]
    end = schedule["end_strength"]
    if not (0 <= first < last and 0 < end <= initial):
        raise ValueError("Invalid strength schedule")
    progress = min(1., max(0., (tokens - first) / (last - first)))
    return end + (initial - end) * (1 + math.cos(math.pi * progress)) / 2


def matching_schedule_checkpoint(saved, requested, checkpoint, max_batch_tokens):
    if saved == requested:
        return True
    rule = requested.get("strength_schedule")
    if rule is None or "strength_schedule" in saved:
        return False
    if saved != {k: v for k, v in requested.items() if k != "strength_schedule"}:
        return False
    start = rule["start_tokens"]
    tokens = checkpoint["tokens"]
    curve = checkpoint["curve"]
    return (start <= tokens < start + max_batch_tokens and len(curve) >= 2
            and curve[-2]["tokens"] < start and curve[-1]["tokens"] == tokens)



def matching_matrix_checkpoint(saved, requested, checkpoint, max_batch_tokens):
    switch = requested.get("matrix_width_switch")
    if switch is None or "matrix_width_switch" in saved:
        return False
    if saved != {key: value for key, value in requested.items() if key != "matrix_width_switch"}:
        return False
    start = switch["start_tokens"]
    tokens = checkpoint["tokens"]
    curve = checkpoint["curve"]
    return (start <= tokens < start + max_batch_tokens and len(curve) >= 2
            and curve[-2]["tokens"] < start and curve[-1]["tokens"] == tokens)
