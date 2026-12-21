"""Exact index embedding and loss-surface transfer on nested uniform grids."""

import numpy as np

from landscape.surface_models import AxisSurface


def nested_factor(old_levels, new_levels):
    if not 2 <= old_levels <= new_levels or (new_levels-1) % (old_levels-1):
        raise ValueError("The new grid must contain every old point")
    return (new_levels-1)//(old_levels-1)


def affine_levels(base_scales, levels, radius):
    bounds = -(levels//2), (levels-1)//2
    scales = {name: 2*radius*value/(levels-1) for name,value in base_scales.items()}
    centers = {name: scale*(.5 if levels%2==0 else 0.) for name,scale in scales.items()}
    return bounds, scales, centers


def promote_surface(previous, levels, radius, *, discard=False):
    old_levels = previous.values.shape[1]
    factor = nested_factor(old_levels, levels)
    result = AxisSurface(len(previous.values), previous.width_codes, previous.rate, previous.damping,
                         coordinates=np.linspace(-radius,radius,levels))
    result.width_codes = previous.width_codes
    if discard:
        return result
    indices = np.arange(levels)
    left = indices//factor
    right = np.minimum(left+1,old_levels-1)
    ratio = ((indices % factor)/factor).astype(np.float32)
    for start in range(0,len(previous.values),1024):
        stop = start+1024
        values = previous.values[start:stop]
        result.values[start:stop] = values[:,left]*(1.-ratio)+values[:,right]*ratio
    result.history = [(axes, old*factor, new*factor, pairs, loss) for axes,old,new,pairs,loss in previous.history]
    return result
