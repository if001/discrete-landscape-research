"""Fixed-capacity mixtures on projected integer weight coordinates."""

import numpy as np


def logsumexp(values):
    max_value=np.max(values,axis=-1,keepdims=True)
    return (max_value+np.log(np.exp(values-max_value).sum(axis=-1,keepdims=True))).squeeze(-1)


class ProjectedField:
    def __init__(self, projection):
        self.projection=np.asarray(projection,dtype=np.float32).copy()
        if self.projection.ndim!=2 or self.projection.shape[0]<1:
            raise ValueError("A projected field needs one or more latent directions")
        self._base=None
        self._value=None

    def pair(self, base, axes, codes):
        if self._base is None or not np.array_equal(self._base,base):
            self._base=base.copy()
            self._value=self.projection @ (base.astype(np.float32)/7.5-1.)
        diff=(codes.astype(float)-base[axes])/7.5
        return self._value,self._value+self.projection[:,axes]@diff

    def energy(self, codes):
        z=self.projection@(np.asarray(codes,dtype=float)/7.5-1.)
        return self.latent_energy(z)

    def predict_delta(self, base, axes, codes):
        old,new=self.pair(base,axes,codes)
        return float(self.latent_energy(new)-self.latent_energy(old))

    def state_dict(self):
        return {"projection":self.projection.copy()}

    def load_state_dict(self, values):
        if set(values)!=set(self.state_dict()) or any(getattr(self,k).shape!=np.shape(v) for k,v in values.items()):
            raise ValueError("Invalid projection field state")
        for name,value in values.items():
            getattr(self,name)[...]=value
        self._base=None
        self._value=None

    def state_bytes(self):
        return sum(a.nbytes for a in self.state_dict().values())


class MixtureField(ProjectedField):
    """Use continuous latent densities as energy factors on an integer lattice."""

    def __init__(self, projection, components, rng, *, heterogenous=False, correlated=False, temperature=1.):
        super().__init__(projection)
        d=self.projection.shape[0]
        self.logits=np.zeros(components)
        self.centers=rng.normal(scale=.55,size=(components,d))
        self.log_scales=rng.uniform(-.55,.25,size=(components,d))
        self.laplace=np.arange(components)%2==1 if heterogenous else np.zeros(components,dtype=bool)
        self.precision_rotations=np.empty((0,d,d))
        if correlated:
            self.precision_rotations=np.stack([np.linalg.qr(rng.normal(size=(d,d)))[0] for _ in range(components)])
        self.temperature=np.array(float(temperature))
        self.counter=np.zeros((),dtype=np.int64)

    def component_log_density(self, latent):
        centered=np.asarray(latent,dtype=float)-self.centers
        if len(self.precision_rotations):
            centered=np.einsum("kij,kj->ki",self.precision_rotations,centered)
        u=centered*np.exp(-self.log_scales)
        gaussian=-.5*np.sum(u*u,axis=1)-.5*u.shape[1]*np.log(2*np.pi)-self.log_scales.sum(axis=1)
        laplace=-np.abs(u).sum(axis=1)-u.shape[1]*np.log(2)-self.log_scales.sum(axis=1)
        return np.where(self.laplace,laplace,gaussian)

    def latent_energy(self, coords):
        values=self.component_log_density(coords)
        return float(-self.temperature*(logsumexp(values+self.logits)-logsumexp(self.logits)))

    def update(self, base, axes, codes, target, *, move_shape=False):
        old,new=self.pair(base,axes,codes)
        old_values,new_values=self.component_log_density(old),self.component_log_density(new)
        slot=int(self.counter)%len(self.logits)
        self.counter+=1
        logits=np.repeat(self.logits[None,:],3,axis=0)
        logits[:,slot]+=np.array([0.,-.35,.35])
        predicted=-self.temperature*(logsumexp(new_values+logits)-logsumexp(old_values+logits))
        i=int(np.argmin(np.abs(target-predicted)))
        self.logits[:]=np.clip(logits[i]-logits[i].mean(),-12.,12.)
        if move_shape:
            coordinate=int(self.counter//len(self.logits))%self.centers.shape[1]
            use_scale=(int(self.counter)//(len(self.logits)*self.centers.shape[1]))%2
            values=self.log_scales if use_scale else self.centers
            original=values[slot,coordinate]
            loss=[abs(target-(self.latent_energy(new)-self.latent_energy(old)))]
            shifts=np.array([0.,-.06,.06])
            for step in shifts[1:]:
                values[slot,coordinate]=np.clip(original+step,-2.5,2.5)
                loss.append(abs(target-(self.latent_energy(new)-self.latent_energy(old))))
            values[slot,coordinate]=np.clip(original+shifts[np.argmin(loss)],-2.5,2.5)
        return float(target-(self.latent_energy(new)-self.latent_energy(old)))

    @property
    def learned_count(self):
        return self.logits.size+self.centers.size+self.log_scales.size

    def state_dict(self):
        keys=("logits","centers","log_scales","laplace","precision_rotations","temperature","counter")
        return super().state_dict()|{key:getattr(self,key).copy() for key in keys}
