"""Matched-Forward learning with signed output proposals and fixed-capacity fields."""

import argparse
import gzip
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
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E505 import run as legacy
from experiments.E508.run import StudyCodes
from experiments.E513.run import ngram,targeted
from experiments.E518.run import factory,proposed_step
from experiments.E525.run import compact_step,dataset_set,init_compact,lattice_for
from experiments.E526.run import files,geometry,observe,records,scores,update
from experiments.E529.real import structured_directions
from landscape.basis_field import BasisField
from landscape.constraint_field import QuadraticConstraint
from landscape.directional_signal import linear_capture,signed_codes,signed_intervention
from landscape.energy_proposals import choose
from landscape.matched_moves import matched_pool
from landscape.panels import sha256,write_json


HISTORICAL={
    "legacy-orthogonal":"orthogonal-256-8",
    "legacy-additive":"pool-gibbs",
    "legacy-joint":"pool-joint-gibbs",
}
BASELINES=(*HISTORICAL,"phase8","matched-uniform","matched-field","fp32","qat")
ARMS={
    "local-control":(0,14,"zero","random"),
    "direction-2":(2,4,"zero","direction"),
    "direction-4":(4,6,"zero","direction"),
    "direction-shuffled":(4,6,"zero","shuffled"),
    "direction-field":(4,6,"U0","direction"),
    "direction-greedy":(4,6,"U0-greedy","direction"),
    "direction-reset":(4,6,"U0-reset","direction"),
    "direction-constraint":(4,6,"U3","direction"),
    "direction-combined":(4,6,"U4","direction"),
}


def query_cost(method):
    if method in ("fp32","qat"):
        return 1
    if method in ("legacy-orthogonal","matched-uniform","matched-field"):
        return 9
    if method in ARMS:
        n,k,_,_=ARMS[method]
        return 1+2*n+k
    return 5


def output_coords(integer):
    name="output.weight"
    slot=integer.names.index(name)
    lo=0 if slot==0 else integer.ends[slot-1]
    return slice(lo,integer.ends[slot]),integer.scales[name]


def constraints_delta(constraint,weight,base,moves,region,weight_scale):
    before=constraint.energy(weight)[0]
    result=[]
    for axes,codes,_ in moves:
        eligible=(axes>=region.start)&(axes<region.stop)
        if not eligible.any():
            result.append(0.)
            continue
        changed=weight.copy()
        local=axes[eligible]-region.start
        changed.ravel()[local]+=(codes[eligible].astype(float)-base[axes[eligible]])*weight_scale
        result.append(float(constraint.energy(changed)[0]-before))
    return np.asarray(result)


@torch.no_grad()
def informed_step(state, field, constraint, calibrator, batch, method, plan, scales, labels, rng, signal_rng, selector):
    direction_count,count,path,mode=ARMS[method]
    base=state.current.astype(np.int8)
    head=state.integer.model.output
    region,wscale=output_coords(state.integer)
    weight=head.weight.detach().cpu().numpy().copy()
    live=linear_capture(state.integer.model,batch,head)
    loss=float(F.cross_entropy(live.logits.flatten(0,1),batch[:,1:].reshape(-1)))
    x=live.inputs.reshape(-1,weight.shape[1]).cpu().numpy()
    y=live.outputs.reshape(-1,weight.shape[0]).cpu().numpy()
    if direction_count:
        supplement,_,extra=signed_intervention(state.integer.model,batch,head,live,direction_count,
                                               plan["output_probe_amplitude"],signal_rng)
        supplement=supplement.reshape(y.shape)
        direction=(supplement.T@x)/len(x)
        if constraint is not None:
            constraint.observe(x,y+supplement-head.bias.detach().cpu().numpy())
    else:
        extra=0
        direction=np.zeros(weight.shape)
    global_pool,_=matched_pool(base,scales,plan["global_move_axes"],plan["global_move_l2"],16,"disjoint",rng)
    local_pool=[]
    keys=set()
    while len(local_pool)<16:
        magnitude=plan["output_code_increment"]
        perturb=direction*np.exp(.75*rng.normal(size=direction.shape)) if direction_count else direction
        a,q=signed_codes(base[region],perturb,plan["output_move_axes"],magnitude,rng,mode=mode)
        key=(a.tobytes(),q.tobytes())
        if key not in keys:
            keys.add(key)
            local_pool.append((a+region.start,q,float(magnitude*wscale*np.sqrt(len(a)))))
    pool=global_pool+local_pool
    if path=="U0-reset":
        field.reset()
    estimate=scores(field,base,pool)
    constraint_score=constraints_delta(constraint,weight,base,pool,region,wscale) if constraint is not None else np.zeros(len(pool))
    if path=="U3":
        estimate=constraint_score
    elif path=="U4":
        estimate=estimate+(calibrator[0]/max(calibrator[1],1e-16))*constraint_score
    local_count=count//2
    global_count=count-local_count
    policy="uniform" if path=="zero" else "minimum" if path=="U0-greedy" else "gibbs-mix"
    chosen=np.r_[choose(estimate[:16],global_count,policy,selector),
                 16+choose(estimate[16:],local_count,policy,selector)]
    selected=[pool[i] for i in chosen]
    deltas=np.array([state.evaluate(batch,(a,q))-loss for a,q,_ in selected])
    for index,(a,q,_),delta in zip(chosen,selected,deltas,strict=True):
        if field is not None:
            if isinstance(field,BasisField):
                field.update(base,a,q,delta)
            else:
                update(field,base,a,q,delta)
        if path=="U4":
            guess=constraint_score[index]
            calibrator += np.array([delta*guess,guess*guess])
    best=int(np.argmin(deltas))
    axes,codes,_=selected[best]
    accepted=[]
    if deltas[best]<0:
        state.set(axes,codes,accepted=True)
        accepted=axes.tolist()
    return {"forwards":1+extra+len(selected),"backwards":0,"intervention_forwards":extra,
            "accepted_axes":accepted,"candidates":records(base,selected,labels,delta=deltas,predicted=estimate[chosen])}


@torch.no_grad()
def matched_step(state,field,batch,plan,scales,labels,rng,selector):
    base=state.current.astype(np.int8)
    pool,_=matched_pool(base,scales,plan["global_move_axes"],plan["global_move_l2"],32,"disjoint",rng)
    prediction=scores(field,base,pool)
    indices=choose(prediction,8,"uniform" if field is None else "gibbs-mix",selector)
    selected=[pool[i] for i in indices]
    measured=observe(state,batch,selected)
    for (a,q,_),delta in zip(selected,measured,strict=True):
        if field is not None:
            if isinstance(field,BasisField):
                field.update(base,a,q,delta)
            else:
                update(field,base,a,q,delta)
    winner=int(np.argmin(measured))
    axes,codes,_=selected[winner]
    accepted=[]
    if measured[winner]<0:
        state.set(axes,codes,accepted=True)
        accepted=axes.tolist()
    return {"forwards":9,"backwards":0,"accepted_axes":accepted,
            "candidates":records(base,selected,labels,delta=measured,predicted=prediction[indices])}


def read_plans():
    _,learning,reference,settings=files()
    configs=ROOT/"configs"/"experiments"
    plan=json.loads((configs/"E531.json").read_text())
    p8=json.loads((configs/"E525.json").read_text())
    settings["pool_size"]=p8["pool_size"]
    return plan,learning,reference,settings


def train(task, seed, method, field_name, steps, budget, plan, learning, ref, settings, out):
    data,tags=dataset_set(task,learning,ref)
    torch.manual_seed(0)
    calibration=legacy.old.Decoder(**ref["model"])
    scales,centers=lattice_for(calibration,legacy.old.DiscreteWeights(calibration,*learning["int4_bounds"]).scales,False)
    torch.manual_seed(seed)
    initial=legacy.old.Decoder(**ref["model"])
    model,integer,optimizer=legacy.build_arm(method,initial,scales,centers,learning,ref)
    state=StudyCodes(integer) if integer is not None else None
    constraint=None
    field=None
    legacy_field=None
    field_groups=None
    if integer is not None:
        scale,_,labels=geometry(integer)
        if method in HISTORICAL:
            legacy_field=factory(HISTORICAL[method],len(state.current),settings)
        if method=="phase8":
            field,field_groups,field_labels,rolling=init_compact("compact-joint-gibbs",integer,settings,seed)
        approach=ARMS[method][2] if method in ARMS else "U0" if method=="matched-field" else "zero"
        if approach in ("U0","U0-reset","U0-greedy","U4"):
            if field_name=="basis":
                field=BasisField(structured_directions(integer,2))
            else:
                field=init_compact("compact-joint-gibbs",integer,settings|{"compact_ratio":plan["compact_ratio"]},seed)[0]
        if approach in ("U3","U4"):
            constraint=QuadraticConstraint(model.output.in_features,model.output.out_features,diagonal=True)
    calibrator=np.zeros(2)
    batch_rng=np.random.default_rng(seed+52520)
    proposal_rng=np.random.default_rng(seed+52517)
    selector=np.random.default_rng(seed+52519)
    signals=np.random.default_rng(seed+53107)
    replay=np.random.default_rng(seed+52518)
    reserved=np.random.default_rng(seed+52588).choice(len(data["train"]),learning["batch_size"],replace=False)
    eligible=np.setdiff1d(np.arange(len(data["train"])),reserved)
    out.mkdir(parents=True)
    selected=None
    history=[]
    visited=set()
    moved=set()
    forward=backward=interventions=0
    elapsed=0.
    with gzip.open(out/"observations.jsonl.gz","wt",compresslevel=3) as trace:
        for i in range(steps+1):
            if i in (0,32,128,280,504,512,steps) or forward in (plan["confirm_forwards"],plan["extended_forwards"]):
                codes=legacy.old.snapshot(method,model,integer)
                summary=legacy.assess_codes(method,initial,codes,scales,centers,learning["int4_bounds"],data["validation"],learning["batch_size"])
                point={"step":i,"forwards":forward,"backwards":backward,"seconds":elapsed,
                       "validation_forwards":summary.pop("forwards"),**summary}
                if tags is not None:
                    from copy import deepcopy
                    from landscape.learning import IntegerState
                    replica=deepcopy(initial)
                    if method=="fp32":
                        replica.load_state_dict(codes)
                    else:
                        replica=IntegerState(replica,codes,scales,learning["int4_bounds"],centers).model
                    point["context"]=targeted(replica,data["validation"],tags["validation"],learning["batch_size"])
                    point["validation_forwards"]+=int(np.ceil(len(data["validation"])/learning["batch_size"]))
                history.append(point)
                if selected is None or selected["nll"]>point["nll"]:
                    selected=point
                    torch.save(codes,out/"selected.pt")
            if i==steps:
                break
            idx=batch_rng.choice(eligible,learning["batch_size"],replace=False)
            batch=data["train"][idx]
            tick=perf_counter()
            if method in ("fp32","qat"):
                row=legacy.old.train_step(method,model,integer,optimizer,batch,selector,proposal_rng,learning)
            elif method in HISTORICAL:
                row=proposed_step(legacy,state,legacy_field,HISTORICAL[method],batch,proposal_rng,replay,settings)
            elif method=="phase8":
                row=compact_step(state,field,field_groups,field_labels,rolling,"compact-joint-gibbs",
                                 batch,task,proposal_rng,selector,settings,i,steps,False)
            elif method in ARMS:
                row=informed_step(state,field,constraint,calibrator,batch,method,plan,scale,labels,proposal_rng,signals,selector)
            else:
                row=matched_step(state,field,batch,plan,scale,labels,proposal_rng,selector)
            elapsed+=perf_counter()-tick
            assert row["forwards"]==query_cost(method)
            forward+=row["forwards"]
            backward+=row["backwards"]
            interventions+=row.get("intervention_forwards",0)
            for candidate in row.get("candidates",[]):
                visited.update(candidate["axes"])
            moved.update(row.get("accepted_axes",[]))
            trace.write(json.dumps({"step":i+1,"batch":idx.tolist(),**row},allow_nan=False)+"\n")
    if budget is not None and method not in ("fp32","qat"):
        assert forward==budget
    state_arrays=lambda obj:None if obj is None else {k:torch.from_numpy(v) for k,v in obj.state_dict().items()}
    torch.save({"codes":legacy.old.snapshot(method,model,integer),"field":state_arrays(field if field is not None else legacy_field),
                "constraint":state_arrays(constraint),"calibrator":torch.from_numpy(calibrator),
                "optimizer":None if optimizer is None else optimizer.state_dict(),
                "rng":{k:r.bit_generator.state for k,r in (("batch",batch_rng),("proposal",proposal_rng),("choice",selector),
                                                            ("signals",signals),("replay",replay))}},out/"end-state.pt")
    if tags is not None:
        short={n:ngram(data["train"].numpy(),data["validation"].numpy(),tags["validation"],n,
                       ref["model"]["vocab"],tags["train"][:,:,0]>0) for n in (1,2,4)}
        write_json(out/"short-validation.json",short)
    return {"dataset":task,"seed":seed,"method":method,"field_variant":field_name,"steps":steps,"forwards":forward,
            "backwards":backward,"intervention_forwards":interventions,"seconds":elapsed,
            "processed_tokens":forward*learning["batch_size"]*(data["train"].shape[1]-1),"validation":history,
            "selected":selected,"reserved":reserved.tolist(),"query_axis_count":len(visited),"accepted_axis_count":len(moved),
            "field_bytes":None if field is None else field.state_bytes(),
            "constraint_bytes":None if constraint is None else constraint.state_bytes(),
            "checkpoint_sha256":sha256((out/"selected.pt").read_bytes())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","pilot","confirm","extend"))
    parser.add_argument("--tasks",nargs="+")
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--methods",nargs="+",choices=(*BASELINES,*ARMS))
    parser.add_argument("--field",choices=("compact","basis"),default="compact")
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    plan,learning,ref,settings=read_plans()
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    out=args.output_root/"E531"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"arguments":vars(args)|{"output_root":str(args.output_root)},
                                 "plan":plan,"reference":ref,"learning":learning,"settings":settings})
    metadata={"commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),"status":"running","device":"cpu",
              "torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()}
    write_json(out/"metadata.json",metadata)
    try:
        smoke=args.mode=="smoke"
        seeds=args.seeds or ([plan["pilot_seed"]] if args.mode in ("smoke","pilot") else plan["seeds"])
        tasks=args.tasks or (["D3"] if smoke else plan["datasets"])
        methods=args.methods or (["direction-4","direction-combined","legacy-orthogonal","qat"] if smoke else [*BASELINES,*ARMS])
        budget=plan["confirm_forwards"] if args.mode=="confirm" else plan["extended_forwards"] if args.mode=="extend" else None
        rows=[]
        for task,seed,method in itertools.product(tasks,seeds,methods):
            steps=4 if smoke else plan["pilot_steps"][task] if budget is None else plan["reference_steps"] if method in ("fp32","qat") else budget//query_cost(method)
            row=train(task,seed,method,args.field,steps,budget,plan,learning,ref,settings,out/task/f"seed-{seed}"/method)
            rows.append(row)
            write_json(out/"summary.json",{"results":rows,"test_evaluated":False})
            print(f"Completed {task} {seed} {method}",flush=True)
        metadata["status"]="completed"
    except BaseException as error:
        metadata.update(status="failed",error=repr(error))
        raise
    finally:
        metadata["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(out/"metadata.json",metadata)
    print(out.resolve(),flush=True)


if __name__=="__main__":
    main()
