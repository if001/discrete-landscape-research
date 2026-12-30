"""Normalize one gradient tensor in code units without retaining its history."""

import math

import torch


def rms_displacement(gradient, scale, strength, minimum_rms):
    change = -gradient / scale
    rms = torch.linalg.vector_norm(change) / math.sqrt(change.numel())
    return change * (strength / rms.clamp_min(minimum_rms)), rms
