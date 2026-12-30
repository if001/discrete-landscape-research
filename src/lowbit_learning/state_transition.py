"""Integer updates with no persistent floating copy of the weight."""

import torch


@torch.no_grad()
def transition(code, displacement, rng, bounds, mode="sr", counter=None, threshold=4, *, observations=None):
    low, high = bounds
    if mode == "counter":
        if counter is None or not 1 <= threshold <= 7:
            raise ValueError("The signed four-bit counter needs a threshold between 1 and 7")
        increment = displacement.clamp(-1, 1)
        draw = torch.rand(code.shape, generator=rng, device=code.device) < increment.abs()
        evidence = (draw * increment.sign()).to(torch.int8)
        if observations is not None:
            observations["evidence_count"] = draw.count_nonzero()
            observations["cancelled_count"] = (counter * evidence < 0).count_nonzero()
        counter.add_(evidence).clamp_(-8, 7)
        pulse = (counter.abs() >= threshold) * counter.sign()
        counter.sub_(threshold * pulse)
        # Consume outward evidence at the boundaries even before a pulse.
        outward = ((code == low) & (counter < 0)) | ((code == high) & (counter > 0))
        if observations is not None:
            observations["threshold_count"] = pulse.count_nonzero()
            observations["boundary_discard_count"] = outward.count_nonzero()
        counter.masked_fill_(outward, 0)
        return (code.to(torch.int16) + pulse).clamp(low, high).to(code.dtype)
    proposed = (code.float() + displacement).clamp(low, high)
    if mode == "round":
        return proposed.round().to(torch.int8)
    if mode != "sr":
        raise ValueError(mode)
    floor = proposed.floor()
    return (floor + (torch.rand(code.shape, generator=rng, device=code.device) < proposed - floor)).to(torch.int8)


@torch.no_grad()
def residual_transition(code, displacement, bounds, counter, threshold=4, *, observations=None):
    """Accumulate clipped real-valued evidence without Bernoulli draws."""
    low, high = bounds
    evidence = displacement.clamp(-1, 1)
    if observations is not None:
        observations["evidence_count"] = evidence.count_nonzero()
        observations["cancelled_count"] = (counter * evidence < 0).count_nonzero()
    counter.add_(evidence)
    pulse = ((counter.abs() >= threshold) * counter.sign()).to(code.dtype)
    counter.sub_(threshold * pulse)
    outward = ((code == low) & (counter < 0)) | ((code == high) & (counter > 0))
    if observations is not None:
        observations["threshold_count"] = pulse.count_nonzero()
        observations["boundary_discard_count"] = outward.count_nonzero()
    counter.masked_fill_(outward, 0)
    return (code.to(torch.int16) + pulse).clamp(low, high).to(code.dtype)
