"""Common deterministic observations for synthetic Phase 9 comparisons."""

import numpy as np


def make_truth(dim, scenario, rng):
    components=min(4,dim)
    true=np.linalg.qr(rng.normal(size=(dim,components)))[0].T
    slopes=rng.uniform(-1,1,dim)/np.sqrt(dim)
    training=None
    if scenario=="linear_constraint":
        x=rng.normal(size=(128,dim))
        y=x@rng.normal(scale=.25,size=dim)
        training=(x,y)
    def energy(point):
        code=np.asarray(point,dtype=float)/7.5-1.
        z=true@code
        if scenario=="additive":
            return float(slopes @ code + np.mean(code**4))
        if scenario=="ridge":
            return float((z[0]+.6*z[1])**2 + .12*(z[1]-.6*z[0])**2)
        if scenario=="modes":
            left=np.sum((z-.6)**2)
            right=np.sum((z+.7)**2)
            return float(min(left,right)+.2*abs(z[0]+z[1]))
        if scenario=="wide_local":
            return float(.3*z[0]**2-1.3*np.exp(-16*((z[0]-.4)**2+(z[1]+.3)**2)))
        if scenario=="sparse":
            return float(.25*np.sum(code[:2]**2) + code[0]*code[-1] + .5*np.cos(code[0]*code[-1]*4.))
        return float(np.mean((training[0]@code-training[1])**2))
    return energy,true,training


def panel(dim, scenario, rng, plan):
    energy,true,training=make_truth(dim,scenario,rng)
    base=rng.integers(4,12,size=dim,dtype=np.int8)
    initial=energy(base)
    used={base.tobytes()}
    def distinct(count):
        rows=[]
        while len(rows)<count:
            candidate=rng.integers(0,16,size=dim,dtype=np.int8)
            if candidate.tobytes() not in used:
                used.add(candidate.tobytes())
                axes=np.flatnonzero(candidate!=base)
                rows.append((axes,candidate[axes],energy(candidate)-initial))
        return rows
    quartets=[]
    for _ in range(4096):
        if len(quartets)==plan["quartets"]:
            break
        axis=rng.choice(dim,2,replace=False)
        u=base.copy()
        v=base.copy()
        u[axis[0]]=rng.integers(0,16)
        v[axis[1]]=rng.integers(0,16)
        both=u.copy()
        both[axis[1]]=v[axis[1]]
        keys={item.tobytes() for item in (u,v,both)}
        if len(keys)!=3 or keys&used:
            continue
        used.update(keys)
        quartets.append([(np.flatnonzero(point!=base),point[point!=base],energy(point)-initial) for point in (u,v,both)])
    if len(quartets)!=plan["quartets"]:
        raise ValueError("Cannot allocate disjoint interaction points")
    seen=distinct(plan["small_observations"] if dim<=4 else plan["observations"])
    held=distinct(plan["reserved"])
    return base,seen,held,quartets,true,training


def projection(kind, base, seen, rank, rng, *, oracle=None, labels=None):
    dim=len(base)
    if kind=="true":
        return oracle[:rank]
    if kind=="structured":
        labels=np.arange(dim)%rank if labels is None else np.asarray(labels)%rank
        result=(labels[None,:]==np.arange(rank)[:,None]).astype(float)
        return result/np.linalg.norm(result,axis=1,keepdims=True).clip(1e-10)
    if kind in ("learned","shuffle"):
        changes=np.zeros((len(seen),dim))
        target=np.empty(len(seen))
        for i,(a,q,d) in enumerate(seen):
            changes[i,a]=(q.astype(float)-base[a])/7.5
            target[i]=d
        centered=target-np.mean(target)
        basis=np.linalg.svd(changes*(np.abs(centered)[:,None]+1e-8)**.5,full_matrices=False)[2][:rank]
        return basis[:,rng.permutation(dim)] if kind=="shuffle" else basis
    return np.linalg.qr(rng.normal(size=(dim,rank)))[0].T
