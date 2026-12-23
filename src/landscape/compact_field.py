"""Fixed-capacity sparse feature fields on the nonperiodic INT4 lattice."""

import numpy as np


def _hash(values):
    x = np.asarray(values,dtype=np.uint64)
    x = (x ^ (x >> np.uint64(16))) * np.uint64(0x45D9F3B)
    x = (x ^ (x >> np.uint64(16))) * np.uint64(0x45D9F3B)
    return x ^ (x >> np.uint64(16))


def _coordinate(codes):
    return codes.astype(np.float64)/7.5-1.


def _basis(x):
    return np.array([x, x*x, np.tanh(3*x)])


class CompactField:
    """Hashed additive features and seeded group projections with optional interactions."""

    def __init__(self, axis_group, coefficient_count, *, seed=0, edges=(), joint=True, rank=2,
                 dynamic_slots=0, direction_width=16, rate=.35, damping=.05, bandwidths=None):
        self.axis_group=np.asarray(axis_group,dtype=np.int32)
        self.size=len(self.axis_group)
        self.n_groups=int(self.axis_group.max())+1
        self.midpoint=7.5
        self.group_norm=np.sqrt(np.bincount(self.axis_group,minlength=self.n_groups))
        self.edges=np.asarray(edges,dtype=np.int32).reshape(-1,2)
        self.rank=rank if joint else 0
        self.seed=int(seed)
        self.rate=float(rate)
        self.damping=float(damping)
        self.bandwidths=np.asarray(bandwidths if bandwidths is not None else [],dtype=np.float64)
        if len(self.bandwidths) and (self.bandwidths.shape!=(3,) or (self.bandwidths<=0).any()):
            raise ValueError("Three positive bandwidths are required")
        self.directions=np.full((dynamic_slots,direction_width),-1,dtype=np.int32)
        self.direction_values=np.zeros((dynamic_slots,direction_width),dtype=np.float32)
        self.active=np.zeros(dynamic_slots,dtype=bool)
        self.projection_features=(2*self.n_groups+len(self.edges))*self.rank
        self.additive_count=coefficient_count-self.projection_features-2*dynamic_slots
        if self.additive_count<3:
            raise ValueError("Insufficient coefficients for the requested fixed feature map")
        self.coefficients=np.zeros(coefficient_count,dtype=np.float32)
        blocks=np.array_split(np.arange(self.additive_count),3)
        self.bucket_lengths=tuple(map(len,blocks))
        self.bucket_offsets=np.cumsum((0,*self.bucket_lengths[:-1]))
        self.scale_ids=np.concatenate([np.full(len(b),i,np.int8) for i,b in enumerate(blocks)]+[
            (np.arange(coefficient_count-self.additive_count,dtype=np.intp)%3).astype(np.int8)])
        self._base=None
        self._projected=None
        self._dynamic=None

    def _signed(self, axes, column):
        keys=np.asarray(axes,np.uint64)+np.uint64((self.seed+1)*100003+(column+1)*99733)
        return np.where(_hash(keys)&1,1.,-1.)

    def _project(self,x,axes):
        labels=self.axis_group[axes]
        return np.asarray([np.bincount(labels,weights=x*self._signed(axes,r),
                                      minlength=self.n_groups)/self.group_norm for r in range(self.rank)]).reshape(self.rank,self.n_groups)

    def _project_features(self,z):
        lo,hi=self.edges.T
        return np.concatenate((z.ravel()**2,np.tanh(z.ravel()),
                               (z[:,lo]*z[:,hi]).ravel()))

    def _prepare(self,base):
        if self._base is not None and np.array_equal(base,self._base):
            return
        self._base=base.copy()
        x=_coordinate(base)
        self._projected=self._project(x,np.arange(self.size)) if self.rank else np.empty((0,self.n_groups))
        self._dynamic=np.zeros(len(self.active))
        for i in np.flatnonzero(self.active):
            keep=self.directions[i]>=0
            self._dynamic[i]=x[self.directions[i,keep]] @ self.direction_values[i,keep]

    def _hashed_indices(self,axes):
        return np.array([self.bucket_offsets[i]+_hash(
            np.asarray(axes,np.uint64)+np.uint64((self.seed+1)*11731+i*7883))%m
            for i,m in enumerate(self.bucket_lengths)],dtype=np.intp)

    def feature_delta(self,base,axes,codes):
        old=base[axes]
        dx=(codes.astype(float)-old)/self.midpoint
        h=self._hashed_indices(axes)
        if len(self.bandwidths):
            centers=np.array([_hash(np.asarray(axes,np.uint64)+i*191)%16 for i in range(3)])/7.5-1.
            before=(_coordinate(old)-centers)/self.bandwidths[:,None]
            after=(_coordinate(codes)-centers)/self.bandwidths[:,None]
            raw=np.exp(-after**2/2)-np.exp(-before**2/2)
        else:
            raw=_basis(_coordinate(codes))-_basis(_coordinate(old))
        differences=raw*np.stack([
            self._signed(axes,20+i) for i in range(3)])
        extras=[]
        if self.rank or len(self.active):
            self._prepare(base)
        if self.rank:
            after=self._projected+self._project(dx,axes)
            extras.append(self._project_features(after)-self._project_features(self._projected))
        if len(self.active):
            after=self._dynamic.copy()
            order=np.argsort(axes)
            sorted_axes=axes[order]
            for i in np.flatnonzero(self.active):
                inds=self.directions[i]
                locate=np.searchsorted(sorted_axes,inds)
                valid=(inds>=0)&(locate<len(axes))
                if valid.any():
                    valid[valid]=sorted_axes[locate[valid]]==inds[valid]
                    after[i]+=dx[order[locate[valid]]] @ self.direction_values[i,valid]
            extras.append(np.r_[after-self._dynamic,after**2-self._dynamic**2])
        extra=np.concatenate(extras) if extras else np.empty(0)
        indices=np.r_[h.ravel(),np.arange(self.additive_count,len(self.coefficients))]
        values=np.r_[differences.ravel(),extra]
        unique,inverse=np.unique(indices,return_inverse=True)
        return unique,np.bincount(inverse,weights=values)

    def energy(self,codes):
        return self.predict_delta(np.zeros_like(codes),np.arange(self.size),codes)

    def predict_delta(self,base,axes,codes):
        idx,delta=self.feature_delta(base,axes,codes)
        return float(self.coefficients[idx] @ delta)

    def update(self,base,axes,codes,delta,*,scale=None):
        idx,d=self.feature_delta(base,axes,codes)
        error=delta-float(self.coefficients[idx] @ d)
        weights=np.ones(len(idx)) if scale is None else (self.scale_ids[idx]==scale).astype(float)
        gated=weights*d
        norm=d @ gated
        if norm:
            denominator=norm*(1.+self.damping) if len(self.bandwidths) else norm+self.damping
            self.coefficients[idx]+=self.rate*error*gated/denominator
        return error

    def add_direction(self,base,axes,codes):
        available=np.flatnonzero(~self.active)
        if not len(available) or not len(axes):
            return False
        slot=available[0]
        d=codes.astype(float)-base[axes]
        subset=np.argsort(-np.abs(d),kind="stable")[:self.directions.shape[1]]
        norm=np.linalg.norm(d[subset])
        if norm==0:
            return False
        self.directions[slot,:len(subset)]=axes[subset]
        self.direction_values[slot,:len(subset)]=d[subset]/norm
        self.active[slot]=True
        self._base=None
        return True

    def reset(self):
        self.coefficients.fill(0)

    @property
    def learned_count(self):
        return len(self.coefficients)+self.direction_values.size

    def state_bytes(self):
        return sum(a.nbytes for a in self.state_dict(copy=False).values())

    def work_bytes(self):
        return sum(a.nbytes for a in (self._base,self._projected,self._dynamic) if a is not None)

    def state_dict(self,copy=True):
        names=("axis_group","group_norm","edges","directions","direction_values","active","coefficients","scale_ids","bandwidths")
        return {n:getattr(self,n).copy() if copy else getattr(self,n) for n in names}

    def load_state_dict(self,state):
        existing=self.state_dict(copy=False)
        if set(existing)!=set(state) or any(array.shape!=state[name].shape for name,array in existing.items()):
            raise ValueError("Saved field has a different fixed capacity")
        for name,array in existing.items():
            array[:]=state[name]
        self._base=None
