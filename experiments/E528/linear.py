"""Check exact constraint accumulation and finite-lattice optima."""

import itertools

import numpy as np

from landscape.constraint_field import QuadraticConstraint


def examples(scenario, dimension, count, rng):
    x=rng.normal(size=(count,dimension))
    if scenario=="correlated":
        x=.45*x+.8*rng.normal(size=(count,1))*rng.choice([-1,1],size=dimension)
    truth=rng.choice([-.5,0,.5],size=dimension)
    y=x@truth
    if scenario=="conflicting":
        y[count//2:]*=-1
    if scenario=="noisy":
        y+=rng.normal(scale=.75,size=count)
    return x,y


def linear_case(seed, dimension, scenario, plan):
    rng=np.random.default_rng([seed,528,dimension,plan["scenarios"].index(scenario)])
    n=plan["constraint_examples"]
    x,y=examples(scenario,dimension,n,rng)
    levels=np.array(plan["levels"])
    if dimension<=4:
        points=np.array(list(itertools.product(levels,repeat=dimension)))
    else:
        points=rng.choice(levels,size=(plan["reserved_candidates"],dimension))
    direct=np.mean((points@x.T-y)**2,axis=1)
    projection=np.linalg.qr(rng.normal(size=(dimension,min(8,max(1,dimension//2)))))[0]
    modes={"dense":QuadraticConstraint(dimension),"diagonal":QuadraticConstraint(dimension,diagonal=True),
           "projected":QuadraticConstraint(dimension,projection=projection)}
    final=[]
    for name,field in modes.items():
        original_size=field.state_bytes()
        for source,target in zip(np.array_split(x,8),np.array_split(y,8),strict=True):
            field.observe(source,target)
            assert field.state_bytes()==original_size
        predicted=field.energy(points)
        cutoff=np.quantile(direct,.1)
        top=np.argsort(predicted)[:max(1,len(predicted)//10)]
        error=np.abs(predicted-direct)
        regret=float(direct[np.argmin(predicted)]-direct.min())
        if name=="dense":
            assert error.max()<plan["exact_atol"],(scenario,dimension,error.max())
            assert regret<plan["exact_atol"],(scenario,dimension,regret)
        rival=np.argsort(direct)[:max(1,len(predicted)//10)]
        final.append({"field":name,"mae":float(error.mean()),"max_error":float(error.max()),
                      "regret":regret,"low_region_precision":float(np.mean(direct[top]<=cutoff)),
                      "low_region_size":len(rival),"state_bytes":original_size})
    return {"dimension":dimension,"scenario":scenario,"seed":seed,"candidates":len(points),
            "exact_lattice":dimension<=4,"results":final,
            "x":x,"y":y,"points":points,"truth":direct}
