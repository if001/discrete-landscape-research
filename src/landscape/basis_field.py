"""Fixed-dimensional signed energy bases on projected coordinates."""

import numpy as np
from .mixture_field import ProjectedField


class BasisField(ProjectedField):
    def __init__(self, projection, *, rate=.35, edges=None):
        super().__init__(projection)
        d=self.projection.shape[0]
        self.edges=np.column_stack(np.triu_indices(d,1)) if edges is None else np.asarray(edges,dtype=int).reshape(-1,2)
        self.coefficients=np.zeros(4*d+len(self.edges))
        self.rate=rate

    def features(self,z):
        a,b=self.edges.T
        return np.r_[z,z*z,np.tanh(2*z),np.exp(-4*z*z),z[a]*z[b]]

    def latent_energy(self,z):
        return float(self.coefficients@self.features(z))

    def update(self,base,axes,codes,delta):
        before,after=self.pair(base,axes,codes)
        d=self.features(after)-self.features(before)
        residual=delta-self.coefficients@d
        self.coefficients+=self.rate*residual*d/(d@d+.05)
        return float(residual)

    def reset(self):
        self.coefficients.fill(0)

    @property
    def learned_count(self):
        return self.coefficients.size

    def state_dict(self):
        return super().state_dict()|{"coefficients":self.coefficients.copy(),"edges":self.edges.copy()}
