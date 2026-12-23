"""Forward-only signals and output perturbations for a single linear projection."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import cross_entropy


@dataclass
class LinearCapture:
    inputs: torch.Tensor
    outputs: torch.Tensor
    logits: torch.Tensor


@torch.no_grad()
def linear_capture(model, tokens, module, perturbation=None):
    captured=[]
    def capture(_, args, output):
        captured.append((args[0].detach(),output.detach()))
        if perturbation is not None:
            return output+perturbation
        return None

    handle=module.register_forward_hook(capture)
    try:
        logits=model(tokens[:,:-1])
    finally:
        handle.remove()
    if len(captured)!=1:
        raise ValueError("Expected one invocation of the specified projection")
    x,h=captured[0]
    return LinearCapture(x,h,logits)


@torch.no_grad()
def signed_intervention(model, tokens, module, capture, count, amplitude, rng):
    shape=capture.outputs.shape
    width=shape[-1]
    directions=rng.choice([-1.,1.],size=(count,width))
    rms=max(float(capture.outputs.square().mean().sqrt()),1e-4)
    epsilon=amplitude*rms
    slopes=[]
    for d in directions:
        shift=torch.as_tensor(d,dtype=capture.outputs.dtype,device=capture.outputs.device)*epsilon
        plus=linear_capture(model,tokens,module,shift).logits
        minus=linear_capture(model,tokens,module,-shift).logits
        targets=tokens[:,1:].reshape(-1)
        scalar=lambda value: float(cross_entropy(value.flatten(0,1),targets))
        slopes.append((scalar(plus)-scalar(minus))/(2*epsilon))
    response = -np.asarray(slopes)@directions/count
    response *= epsilon/max(float(np.sqrt(np.mean(response**2))),1e-10)
    return np.broadcast_to(response, shape).copy(),np.asarray(slopes),2*count


@torch.no_grad()
def direct_projection(capture, targets, amplitude, rng):
    residual=capture.logits.softmax(dim=-1)
    residual.scatter_add_(-1, targets[...,None], -torch.ones_like(targets[...,None],dtype=residual.dtype))
    n=residual.shape[-1]
    projection=rng.choice([-1.,1.],size=(n,capture.outputs.shape[-1]))/np.sqrt(n)
    direction=-(residual.cpu().numpy() @ projection)
    rms=max(float(capture.outputs.square().mean().sqrt()),1e-4)
    direction*=amplitude*rms/max(float(np.sqrt(np.mean(direction**2))),1e-10)
    return direction,projection


def signed_codes(base, direction, count, magnitude, rng, *, mode="direction"):
    """Match real changes exactly within a single matrix with shared scale."""
    base=np.asarray(base,dtype=np.int16)
    direction=np.asarray(direction,dtype=float).reshape(-1)
    left=base>=magnitude
    right=base+magnitude<=15
    if not (left|right).all() or len(direction)!=len(base) or count>len(base):
        raise ValueError("Requested moves cannot fit the quantization lattice")
    if mode=="random":
        values=rng.uniform(-1,1,len(base))
    else:
        values=direction.copy()
        if mode=="shuffled":
            values*=rng.choice([-1,1],size=len(base))
        if mode=="magnitude":
            values=np.abs(values)*rng.choice([-1,1],size=len(base))
    requested=values>=0
    sign=np.where(requested & right | ~left,1,-1)
    admissible=sign*values
    if mode=="random":
        axes=np.sort(rng.choice(len(base),count,replace=False))
    else:
        axes=np.sort(np.argsort(-admissible,kind="stable")[:count])
    return axes,(base[axes]+sign[axes]*magnitude).astype(np.int8)
