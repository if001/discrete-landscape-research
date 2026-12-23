"""Gaussian and compact-support bases with fixed centers across bandwidths."""

import numpy as np

from .mixture_field import ProjectedField


class RangeField(ProjectedField):
    def __init__(self,projection,centers,widths,*,compact=False,rate=.35):
        super().__init__(projection)
        self.centers=np.asarray(centers,dtype=float).copy()
        self.widths=np.asarray(widths,dtype=float).copy()
        self.weights=np.zeros((len(widths),len(centers)),dtype=float)
        self.compact=compact
        self.rate=rate
        if self.centers.ndim!=2 or self.centers.shape[1]!=self.projection.shape[0] or (self.widths<=0).any():
            raise ValueError("Invalid fixed center or width shape")

    def features(self,latent):
        distance=np.linalg.norm(self.centers-latent,axis=1)[None,:]/self.widths[:,None]
        if self.compact:
            return np.maximum(0.,1.-distance)**4*(4*distance+1)
        return np.exp(-.5*distance**2)

    def latent_energy(self,coords):
        return float(np.sum(self.weights*self.features(coords)))

    def update(self,base,axes,codes,target,*,band=None):
        old,new=self.pair(base,axes,codes)
        d=self.features(new)-self.features(old)
        residual=target-np.sum(self.weights*d)
        if band is None:
            update=d
        else:
            update=np.zeros_like(d)
            update[band]=d[band]
        self.weights+=self.rate*residual*update/(np.sum(update**2)+.001)
        return float(residual)

    def reset(self):
        self.weights.fill(0.)

    @property
    def learned_count(self):
        return self.weights.size

    def state_dict(self):
        return super().state_dict()|{"centers":self.centers.copy(),"widths":self.widths.copy(),"weights":self.weights.copy()}
