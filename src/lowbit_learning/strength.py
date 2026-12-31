"""Normalize one gradient tensor in code units without retaining its history."""

import math

import torch


def rms_displacement(gradient, scale, strength, minimum_rms):
    return normalize_signal(-gradient / scale, strength, minimum_rms)


def normalize_signal(change, strength, minimum_rms):
    rms = torch.linalg.vector_norm(change) / math.sqrt(change.numel())
    return change * (strength / rms.clamp_min(minimum_rms)), rms


def continuous_rms_delta(gradient, scale, strength, minimum_rms, threshold=4):
    displacement, rms = rms_displacement(gradient, scale, strength, minimum_rms)
    return displacement.clamp_(-1, 1).mul_(scale / threshold), rms
