"""Integer updates with no persistent floating copy of the weight."""

import torch


@torch.no_grad()
def transition(code, displacement, rng, bounds, mode="sr", counter=None, threshold=4):
    low, high = bounds
    if mode == "counter":
        if counter is None or not 1 <= threshold <= 7:
            raise ValueError("The signed four-bit counter needs a threshold between 1 and 7")
        increment = displacement.clamp(-1, 1)
        draw = torch.rand(code.shape, generator=rng, device=code.device) < increment.abs()
        counter.add_((draw * increment.sign()).to(torch.int8)).clamp_(-8, 7)
        pulse = (counter.abs() >= threshold) * counter.sign()
        counter.sub_(threshold * pulse)
        # Consume outward evidence at the boundaries even before a pulse.
        outward = ((code == low) & (counter < 0)) | ((code == high) & (counter > 0))
        counter.masked_fill_(outward, 0)
        return (code.to(torch.int16) + pulse).clamp(low, high).to(code.dtype)
    proposed = (code.float() + displacement).clamp(low, high)
    if mode == "round":
        return proposed.round().to(torch.int8)
    if mode != "sr":
        raise ValueError(mode)
    floor = proposed.floor()
    return (floor + (torch.rand(code.shape, generator=rng, device=code.device) < proposed - floor)).to(torch.int8)
