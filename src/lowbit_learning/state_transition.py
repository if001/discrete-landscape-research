"""Integer updates with no persistent floating copy of the weight."""

import torch


@torch.no_grad()
def transition(code, displacement, rng, bounds, mode="sr", counter=None, threshold=4, *, observations=None, width=1, measure_clamp=False):
    low, high = bounds
    if type(width) is not int or not 1 <= width <= 255 or (width != 1 and mode != "counter"):
        raise ValueError("Only the integer counter supports pulse widths from 1 through 255")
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
        move = pulse if width == 1 else pulse.to(torch.int16) * width
        proposed = code.to(torch.int16) + move
        if observations is not None and measure_clamp:
            observations["pulse_clamp_count"] = ((proposed < low) | (proposed > high)).count_nonzero()
        return proposed.clamp(low, high).to(code.dtype)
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


@torch.no_grad()
def convert_counter_width(code, counter, bounds, old_width, new_width, threshold=4):
    """Carry the signed residual into the narrower code-step units."""
    if not 1 <= new_width < old_width <= 255 or old_width % new_width or not 1 <= threshold <= 7:
        raise ValueError("Counter conversion requires a narrower integer divisor and a valid threshold")
    low, high = bounds
    evidence = counter.to(torch.int16) * (old_width // new_width)
    pulses = torch.div(evidence, threshold, rounding_mode="trunc")
    proposed = code.to(torch.int16) + new_width * pulses
    updated = proposed.clamp(low, high)
    pending = evidence - threshold * pulses
    outward = ((updated == low) & (pending < 0)) | ((updated == high) & (pending > 0))
    pending.masked_fill_(outward, 0)
    # The deficit is signed in code units multiplied by the threshold.
    lost = old_width * counter.to(torch.int16) - (updated - code) * threshold - new_width * pending
    return updated.to(code.dtype), pending.to(counter.dtype), lost, proposed != updated


@torch.no_grad()
def fine_residual_transition(code, displacement, rng, bounds, counter, width, mode, *, observations=None):
    """Use real evidence or 1/16-unit stochastic evidence at the same pulse threshold."""
    factor = 16 if mode == "Q-residual" else 1
    evidence = displacement.clamp(-1., 1.)
    if factor == 16:
        magnitude = evidence.abs().mul_(factor)
        floor = magnitude.floor()
        draw = torch.rand(code.shape, device=code.device, generator=rng)
        evidence = ((floor + (draw < magnitude - floor)) * evidence.sign()).to(torch.int16)
        total = counter.to(torch.int16) + evidence
    else:
        # Match the random-stream positions of later vector tensors.
        torch.rand(code.shape, device=code.device, generator=rng)
        total = counter + evidence
    threshold = 4 * factor
    pulse = (total.abs() >= threshold) * total.sign()
    residual = total - threshold * pulse
    low, high = bounds
    proposed = code.to(torch.int16) + width * pulse.to(torch.int16)
    updated = proposed.clamp(low, high)
    outward = ((updated == low) & (residual < 0)) | ((updated == high) & (residual > 0))
    if observations is not None:
        observations.update(evidence_count=evidence.count_nonzero(),
                            cancelled_count=((counter * evidence) < 0).count_nonzero(),
                            threshold_count=pulse.count_nonzero(),
                            boundary_discard_count=outward.count_nonzero(),
                            pulse_clamp_count=(proposed != updated).count_nonzero())
        discarded = (proposed - updated).abs().double() * (threshold / width) + residual.abs().double() * outward
        observations["boundary_evidence_units"] = discarded.sum() / factor
    counter.copy_(residual.masked_fill_(outward, 0))
    return updated.to(code.dtype)


@torch.no_grad()
def narrow_fine_residual(code, counter, bounds, old_width, new_width, factor):
    if not 1 <= new_width < old_width <= 255 or old_width % new_width:
        raise ValueError("Expected a smaller divisor of the old pulse width")
    threshold = 4 * factor
    widened = counter.to(torch.int32) if factor == 16 else counter
    evidence = widened * (old_width // new_width)
    pulses = torch.div(evidence, threshold, rounding_mode="trunc")
    proposed = code.to(torch.int32) + pulses.to(torch.int32) * new_width
    low, high = bounds
    updated = proposed.clamp(low, high)
    pending = evidence - pulses * threshold
    pending.masked_fill_(((updated == low) & (pending < 0)) | ((updated == high) & (pending > 0)), 0)
    lost = widened * old_width - (updated - code) * threshold - pending * new_width
    return updated.to(code.dtype), pending.to(counter.dtype), lost, proposed != updated
