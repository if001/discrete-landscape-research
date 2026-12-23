"""Measure energy, mixture and constraint fields on matched observations."""

import argparse
import itertools
import json
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E514.run import ranks
from experiments.E529.artificial import panel, projection
from landscape.basis_field import BasisField
from landscape.compact_field import CompactField
from landscape.constraint_field import QuadraticConstraint
from landscape.joint_surface import JointSurface, Observation
from landscape.mixture_field import MixtureField
from landscape.panels import write_json


class ConstraintAdapter:
    def __init__(self, field):
        self.field=field

    def predict_delta(self,base,axes,codes):
        after=base.copy()
        after[axes]=codes
        left,right=self.field.energy(np.stack([base,after]).astype(float)/7.5-1.)
        return float(right-left)

    def state_dict(self):
        return self.field.state_dict()

    def state_bytes(self):
        return self.field.state_bytes()

    @property
    def learned_count(self):
        return self.field.gram.size+self.field.cross.size+1


def quantify(field, base, seen, held, quartets, method, *, train=True):
    capacity=field.state_bytes()
    start=perf_counter()
    if train:
        for a,q,d in seen:
            if isinstance(field,JointSurface):
                field.update(Observation(base,a,q,d))
            elif isinstance(field,MixtureField):
                field.update(base,a,q,d,move_shape="shape" in method)
            else:
                field.update(base,a,q,d)
    update_time=perf_counter()-start
    start=perf_counter()
    predicted=np.array([field.predict_delta(base,a,q) for a,q,_ in held])
    truth=np.asarray([d for _,_,d in held])
    mixed=[]
    for group in quartets:
        contrasts=[field.predict_delta(base,a,q)-d for a,q,d in group]
        mixed.append(abs(contrasts[2]-contrasts[1]-contrasts[0]))
    latency=perf_counter()-start
    final_capacity=field.state_bytes()
    if not isinstance(field,JointSurface):
        assert final_capacity==capacity
    residual=float(np.mean(np.abs(truth-predicted)))
    denom=float(np.abs(truth).mean())
    active=int(np.count_nonzero(np.abs(truth)>1e-10))
    upper=float(np.quantile(truth,.1))
    chosen=np.argsort(predicted)[:max(1,len(truth)//10)]
    correlation=None if np.ptp(predicted)<1e-12 or np.ptp(truth)<1e-12 else float(np.corrcoef(ranks(predicted),ranks(truth))[0,1])
    learned=field.learned_count if hasattr(field,"learned_count") else field.values.size
    return {"method":method,"M":learned,"state_bytes":final_capacity,"initial_state_bytes":capacity,"fit_seconds":update_time,"eval_seconds":latency,
            "mae":residual,"rmae":residual/denom if denom>1e-10 else None,"mean_abs_truth":denom,
            "mixed_difference_mae":float(np.mean(mixed)),"regret":float(truth[np.argmin(predicted)]-truth.min()),
            "sign_accuracy":float(np.mean(np.sign(predicted[abs(truth)>1e-10])==np.sign(truth[abs(truth)>1e-10]))) if active else None,
            "top_precision":float(np.mean(truth[chosen]<=upper)),"rank_correlation":correlation,
            "prediction":predicted.tolist()}


class RbfAdapter(JointSurface):
    def state_bytes(self):
        return self.bytes()


def evaluate_artificial(dim,scenario,seed,plan,out):
    rng=np.random.default_rng([seed,529,dim,plan["scenarios"].index(scenario)])
    base,seen,held,quartets,known,training=panel(dim,scenario,rng,plan)
    temperature=float(np.std([d for _,_,d in seen]))+.00001
    latent=min(dim,4)
    p=projection("random",base,seen,latent,rng)
    g=np.arange(dim,dtype=np.int32)%min(dim,4)
    fieldsets={
        "F0-add":RbfAdapter(dim), "F0-joint":RbfAdapter(dim,joint_width=4.,max_bytes=plan["state_cap_bytes"]),
        "F1-add":CompactField(np.zeros(dim,dtype=int),max(64,dim),seed=seed,joint=False),
        "F1-joint":CompactField(g,max(64,dim),seed=seed,joint=True),
        "F4-random":BasisField(p)}
    for kind in ("structured","learned","shuffle","true"):
        fieldsets[f"F4-{kind}"]=BasisField(projection(kind,base,seen,min(latent,len(known)),rng,oracle=known,
                                                     labels=np.arange(dim)//max(1,dim//latent)))
    if dim<=4:
        for k,rank in itertools.product(plan["component_counts"],sorted({min(d,dim) for d in plan["latent_dimensions"]})):
            p1=projection("random",base,seen,rank,np.random.default_rng([seed,52909,rank]))
            for kind,heterogenous,correlated in (("F2-diagonal",False,False),("F2-correlated",False,True),("F3-mixed",True,False)):
                fieldsets[f"{kind}-k{k}-d{rank}"]=MixtureField(p1,k,np.random.default_rng([seed,52910,rank,k]),
                                  heterogenous=heterogenous,correlated=correlated,temperature=temperature)
    else:
        for tag,hetero in (("F2",False),("F3",True)):
            fieldsets[f"{tag}-shape"]=MixtureField(p,4,np.random.default_rng([seed,52911]),heterogenous=hetero,temperature=temperature)
    if training is not None:
        for suffix,field in (("exact",QuadraticConstraint(dim)),("projected",QuadraticConstraint(dim,projection=p.T))):
            field.observe(*training)
            fieldsets[f"F5-{suffix}"]=ConstraintAdapter(field)
    result=[]
    for method,model in fieldsets.items():
        row=quantify(model,base,seen,held,quartets,method,train=not method.startswith("F5"))
        if isinstance(model,MixtureField):
            probability=np.exp(model.logits-model.logits.max())
            probability/=probability.sum()
            row["largest_component"]=float(probability.max())
            row["minimum_scale"]=float(np.exp(model.log_scales).min())
        result.append(row)
    def encode(items):
        return [{"axes":a.tolist(),"codes":q.tolist(),"delta":d} for a,q,d in items]
    write_json(out/f"synthetic-{dim}-{scenario}-{seed}.json",
               {"base":base.tolist(),"fit":encode(seen),"holdout":encode(held),
                "quartets":[encode(items) for items in quartets],"true_directions":known.tolist(),"results":result})
    return {"dimension":dim,"scenario":scenario,"seed":seed,"zero_mae":float(np.mean(np.abs([d for _,_,d in held]))),
            "results":[{key:value for key,value in row.items() if key!="prediction"} for row in result]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("artificial","smoke"))
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E529.json").read_text())
    now=datetime.now(timezone.utc)
    out=args.output_root/"E529"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":plan,"mode":args.mode})
    env={"status":"running","device":"cpu","numpy":np.__version__,"platform":platform.platform(),
         "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip()}
    write_json(out/"metadata.json",env)
    try:
        dim, scenarios, seeds=(plan["dimensions"],plan["scenarios"],plan["seeds"]) if args.mode=="artificial" else ([2],["ridge","linear_constraint"],[529])
        if args.mode=="smoke":
            plan=plan|{"component_counts":[2],"latent_dimensions":[2]}
        rows=[]
        for d,scenario,s in itertools.product(dim,scenarios,seeds):
            rows.append(evaluate_artificial(d,scenario,s,plan,out))
            write_json(out/"summary.json",rows)
            print(f"Completed {d} {scenario} {s}",flush=True)
        env["status"]="completed"
    except BaseException as error:
        env.update(status="failed",error=repr(error))
        raise
    finally:
        env["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(out/"metadata.json",env)
    print(out.resolve(),flush=True)


if __name__=="__main__":
    main()
