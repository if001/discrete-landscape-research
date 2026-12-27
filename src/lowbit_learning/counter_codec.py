"""Losslessly pack the signed states that survive between updates."""

import numpy as np
import torch


def residual_bits(threshold):
    if threshold < 1:
        raise ValueError("A threshold must be positive")
    return 0 if threshold == 1 else 1 + (threshold - 1).bit_length()


def pack_residual(counter, threshold):
    bits = residual_bits(threshold)
    values = counter.detach().numpy().reshape(-1)
    if np.any(values <= -threshold) or np.any(values >= threshold):
        raise ValueError("Counter contains evidence that has not yet been consumed")
    unsigned = values.astype(np.uint8)
    little_endian = (unsigned[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    return torch.from_numpy(np.packbits(little_endian.reshape(-1), bitorder="little"))


def unpack_residual(payload, shape, threshold):
    bits = residual_bits(threshold)
    size = int(np.prod(shape))
    if payload.numel() != (size * bits + 7) // 8:
        raise ValueError("Counter byte length disagrees with the shape and threshold")
    if bits == 0:
        return torch.zeros(shape, dtype=torch.int8)
    weights = 1 << np.arange(bits, dtype=np.int16)
    groups = np.unpackbits(payload.numpy(), bitorder="little", count=size * bits).reshape(size, bits)
    unsigned = groups @ weights
    high_bit = 1 << (bits - 1)
    signed = (unsigned ^ high_bit) - high_bit
    if np.any(signed <= -threshold) or np.any(signed >= threshold):
        raise ValueError("Packed data encodes unused counter values")
    return torch.from_numpy(signed.astype(np.int8).reshape(shape))
