"""Sequential affine-lattice comparisons with test held until methods are locked."""

import argparse
import copy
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
from torch.func import functional_call

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))
from experiments.E505 import run as legacy
from experiments.E508.run import StudyCodes
from experiments.E513.run import targeted, ngram
from experiments.E514.run import metrics,write_json
from experiments.E515.run import move
from experiments.E517.run import candidate_pool
from experiments.E518.run import factory,proposed_step
from experiments.E519.groups import GroupedSurface,group_step
from experiments.E520.run import ComposedRows,candidate_key
from experiments.E521.run import mask_for
from experiments.E522.run import dynamic_move,make_field,real_partitions
from experiments.E523.run import stage
from landscape.context_data import generate
from landscape.deformation_signal import capture,local_features
from landscape.energy_proposals import choose
from landscape.field_grouping import groups_for,group_index
from landscape.joint_surface import Observation
from landscape.learning import IntegerState,datasets_for
from landscape.panels import sha256


def dataset_set(task,learning,ref):
    if task in ("D1","D2"):
        return datasets_for(task,learning,ref),None
    collection=generate(task,ref["data"],ref["model"]["context"],51353)
    return {key:torch.from_numpy(value[0]) for key,value in collection.items()},{key:value[1] for key,value in collection.items()}


def lattice_for(model,scales,matrix):
    scales=dict(scales)
    centers={}
    if not matrix:
        for name,param in model.named_parameters():
            if name not in scales:
                norm=name.endswith("weight") and param.ndim==1
                centers[name]=float(norm)
                scales[name]=1/32 if norm else 1/64
    return scales,centers


def group_observations(state,field,batch,rng,choice_rng,settings,task,composed):
    from experiments.E516.run import group_values

    model=state.integer.model
    base=state.current.astype(np.int8)
    mask=mask_for(task,batch)
    with torch.no_grad():
        anchor,weights=group_values(model(batch[:,:-1]),batch,mask,False)
    field.weights=weights
    t=perf_counter()
    generator=ComposedRows(field) if composed else field
    pool=candidate_pool(generator,base,settings["pool_size"],rng,rng)
    scores=np.asarray([field.predict_delta(base,a,q) for a,q in pool])
    selected=choose(scores,4,"gibbs",choice_rng)
    time=perf_counter()-t
    rows=[]
    for i in selected:
        a,q=pool[i]
        state.set(a,q)
        try:
            with torch.no_grad():
                candidate,_=group_values(model(batch[:,:-1]),batch,mask,False)
        finally:
            state.set(a,base[a])
        t=perf_counter()
        error=field.observe(base,a,q,candidate-anchor,group=True)
        rows.append({"axes":a.tolist(),"codes":q.tolist(),"delta":float(weights@(candidate-anchor)),
                     "group_delta":(candidate-anchor).tolist(),"error":error,"fit_seconds":perf_counter()-t})
    best=min(rows,key=lambda r:r["delta"])
    accepted=best["axes"] if best["delta"]<0 else []
    if accepted:
        state.set(accepted,best["codes"],accepted=True)
    field.changed_rows.clear()
    return {"forwards":5,"backwards":0,"accepted_axes":accepted,"candidates":rows,
            "proposal_seconds":time,"anchor":float(weights@anchor)}


def parameter_replacement(integer,axes,q):
    starts=np.r_[0,integer.ends[:-1]]
    groups=np.searchsorted(integer.ends,axes,side="right")
    values={}
    for i in np.unique(groups):
        name=integer.names[i]
        subset=groups==i
        index=torch.from_numpy(axes[subset]-starts[i])
        codes=torch.from_numpy(q[subset]).to(integer.params[name].dtype)
        p=integer.params[name].detach().clone()
        p.view(-1)[index]=codes*integer.scales[name]+integer.centers.get(name,0.)
        values[name]=p
    return values


def partial_loss(model,batch,replacements,cache):
    if cache is None:
        logits=functional_call(model,replacements,(batch[:,:-1],))
        route="full"
    else:
        logits,route=cache.logits(replacements)
    return float(F.cross_entropy(logits.flatten(0,1),batch[:,1:].reshape(-1))),route


def local_priority(groups,rolling):
    if not rolling.sum():
        return None
    return .5/len(groups)+.5*rolling/rolling.sum()


def init_compact(method,integer,settings,seed):
    partitions=real_partitions(integer,seed)
    variant="F1" if "additive" in method else "F5"
    if "direction" in method:
        variant="dynamic"
    field=make_field(variant,partitions,settings["compact_ratio"],seed)
    # Keep one width in the reference and the same three width banks in mixed and staged.
    widths=settings["scales"] if "staged" in method or "mixed" in method else [settings["scales"][1]]*3
    field.bandwidths=np.asarray(widths,dtype=np.float64)
    groups=groups_for(integer.names,[integer.codes[key].numel() for key in integer.names],"function")
    return field,groups,group_index(groups,len(partitions["F1"])),np.zeros(len(groups),dtype=np.float64)


@torch.no_grad()
def compact_step(state,field,groups,labels,rolling,method,batch,task,rng,choice_rng,settings,i,limit,partial):
    base=state.current.astype(np.int8)
    if method.endswith("-reset"):
        field.reset()
        rolling.fill(0)
    cache=None
    if partial:
        from landscape.partial_forward import DecoderPrefixCache

        cache=DecoderPrefixCache(state.integer.model,batch[:,:-1].contiguous())
    if "signal" in method:
        anchor_info=capture(state.integer.model,batch,task,mask_for(task,batch),groups)
        anchor=anchor_info.loss
    else:
        anchor_info=None
        anchor=(float(F.cross_entropy(cache.baseline.flatten(0,1),batch[:,1:].reshape(-1))) if cache is not None
                else float(legacy.old.token_loss(state.integer.model,batch)))
    t=perf_counter()
    pool=[]
    keys=set()
    probabilities=local_priority(groups,rolling) if anchor_info else None
    names=list(groups)
    chosen_by="minimum" if "greedy" in method else "uniform" if "uniform" in method else "gibbs"
    for index in range(settings["pool_size"]):
        while True:
            if index%2==0:
                a,q=move(base,rng,128)
            elif "direction" in method and index%4==1:
                a,q=dynamic_move(field,base,rng)
            else:
                group=int(rng.choice(len(names),p=probabilities))
                region=groups[names[group]]
                local,q=move(base[region],rng,min(128,len(region)))
                a=region[local]
            key=candidate_key(a,q)
            if key not in keys:
                keys.add(key)
                pool.append((a,q))
                break
    estimate=np.array([field.predict_delta(base,*candidate) for candidate in pool])
    selected=choose(estimate,4,chosen_by,choice_rng)
    if i%16==0 and 0 not in selected:
        # Preserve independent exploration on the same cadence across capacity ablations.
        selected[-1]=0
    proposal_time=perf_counter()-t
    route_counts={}
    rows=[]
    for index in selected:
        a,q=pool[index]
        if cache is not None:
            changed=parameter_replacement(state.integer,a,q.astype(np.int16)+state.integer.bounds[0])
            value,route=partial_loss(state.integer.model,batch,changed,cache)
            route_counts[route]=route_counts.get(route,0)+1
        elif anchor_info is not None:
            state.set(a,q)
            try:
                after=capture(state.integer.model,batch,task,mask_for(task,batch),groups)
            finally:
                state.set(a,base[a])
            value=after.loss
            local,_=local_features(anchor_info,after,groups)
            contrast=abs(after.rule_loss[1]-anchor_info.rule_loss[1])
            relative=contrast/max(abs(value-anchor),1e-6)
            rolling[:]=.98*rolling+.02*local*(relative/(1+relative))
        else:
            value=state.evaluate(batch,(a,q))
        delta=value-anchor
        t=perf_counter()
        error=field.update(base,a,q,delta,scale=stage(i,limit) if "staged" in method else None)
        if "direction" in method and delta<0 and i%32==0:
            field.add_direction(base,a,q)
        rows.append({"axes":a.tolist(),"codes":q.tolist(),"delta":delta,"error":error,
                     "fit_seconds":perf_counter()-t,"prediction":float(estimate[index]),
                     "l2_codes":float(np.linalg.norm(q.astype(float)-base[a]))})
    best=min(rows,key=lambda r:r["delta"])
    accepted=best["axes"] if best["delta"]<0 else []
    if accepted:
        state.set(accepted,best["codes"],accepted=True)
    return {"forwards":5,"backwards":0,"accepted_axes":accepted,"candidates":rows,
            "proposal_seconds":proposal_time,"partial_routes":route_counts,
            "cache_bytes":0 if cache is None else cache.bytes(),"anchor":anchor}


def fixed_probe(state,field,batch,seed,count,task):
    if state is None or field is None:
        return None,0
    rng=np.random.default_rng(seed)
    base=state.current.astype(np.int8)
    anchor=float(legacy.old.token_loss(state.integer.model,batch))
    rows=[]
    weights=None
    if isinstance(field,GroupedSurface):
        weights=field.weights
        ratio=float(mask_for(task,batch).float().mean())
        field.weights=np.array([1-ratio,ratio])
    try:
        for i in range(count):
            axes,q=move(base,rng,1 if i%2==0 else 128)
            predicted=field.predict_delta(base,axes,q)
            actual=state.evaluate(batch,(axes,q))-anchor
            rows.append({"axes":axes.tolist(),"codes":q.tolist(),"prediction":predicted,"actual":actual})
    finally:
        if weights is not None:
            field.weights=weights
    return {"moves":rows,**metrics(np.asarray([r["prediction"] for r in rows]),np.asarray([r["actual"] for r in rows]))},count+1


def train(initial,scales,centers,learning,ref,settings,plan,data,tags,task,seed,method,steps,out,partial,historic=False):
    model,integer,optimizer=legacy.build_arm(method,initial,scales,centers,learning,ref)
    mutable=StudyCodes(integer) if integer is not None else None
    compact=method.startswith("compact-")
    grouped=method.startswith("group-")
    if compact:
        field,groups,labels,rolling=init_compact(method,integer,settings,seed)
    elif grouped:
        field=GroupedSurface(len(mutable.current))
    else:
        field=factory(method,len(mutable.current) if mutable is not None else 0,settings)
    choices=np.random.default_rng(seed+(50201 if historic else 52519))
    rng=np.random.default_rng(seed+(50301 if historic else 52517))
    replay=np.random.default_rng(seed+(50501 if historic else 52518))
    locked_anchors=np.random.default_rng(seed+52588).choice(len(data["train"]),learning["batch_size"],replace=False)
    training_rows=np.setdiff1d(np.arange(len(data["train"])),locked_anchors)
    batches=np.random.default_rng(seed+52520)
    old_batches=torch.Generator().manual_seed(learning["data_seed"]+100+seed) if historic else None
    eval_steps=set(plan["checkpoints"])|{steps}
    if method in ("qat","fp32"):
        eval_steps.update(plan["reference_checkpoints"])
    forwards=backwards=extra=0
    validation=[]
    probe_rows=[]
    visited,accepted=set(),set()
    selected=None
    elapsed=0.
    candidate_seconds=0.
    with gzip.open(out/"observations.jsonl.gz","wt",compresslevel=3) as log:
        for i in range(steps+1):
            if i in eval_steps or forwards in plan["forward_budgets"]:
                snapshot=legacy.old.snapshot(method,model,integer)
                result=legacy.assess_codes(method,initial,snapshot,scales,centers,learning["int4_bounds"],
                                           data["validation"],learning["batch_size"])
                info={"step":i,"forwards":forwards,"backwards":backwards,"tokens":forwards*learning["batch_size"]*ref["model"]["context"],
                      "presented_tokens":i*learning["batch_size"]*ref["model"]["context"],"elapsed_seconds":elapsed,
                      "validation_forwards":result.pop("forwards"),**result}
                if task in ("D3","D4"):
                    replica=copy.deepcopy(initial)
                    if method=="fp32":
                        replica.load_state_dict(snapshot)
                    else:
                        replica=IntegerState(replica,snapshot,scales,learning["int4_bounds"],centers).model
                    info["context"]=targeted(replica,data["validation"],tags["validation"],learning["batch_size"])
                    extra+=(len(data["validation"])+learning["batch_size"]-1)//learning["batch_size"]
                validation.append(info)
                if selected is None or info["nll"]<selected["nll"]:
                    selected=info
                    torch.save(snapshot,out/"selected.pt")
                if i in eval_steps and field is not None:
                    check,n=fixed_probe(mutable,field,data["train"][locked_anchors],seed+52589,plan["probe_count"],task)
                    extra+=n
                    probe_rows.append({"step":i,**check})
            if i==steps:
                break
            if historic:
                part=torch.randint(len(data["train"]),(learning["batch_size"],),generator=old_batches).numpy()
            else:
                part=batches.choice(training_rows,learning["batch_size"],replace=False)
            batch=data["train"][part]
            t=perf_counter()
            if method in ("qat","fp32"):
                row=legacy.old.train_step(method,model,integer,optimizer,batch,choices,rng,learning)
            elif compact:
                row=compact_step(mutable,field,groups,labels,rolling,method,batch,task,rng,choices,settings,i,steps,
                                 partial and "signal" not in method)
            elif method=="group-legacy" and historic:
                row=group_step(task,mutable,field,"pooled-group-widths",batch,rng,settings)
            elif grouped:
                row=group_observations(mutable,field,batch,rng,choices,settings,task,method=="group-composed")
            else:
                row=proposed_step(legacy,mutable,field,method,batch,rng,replay,settings)
            elapsed+=perf_counter()-t
            candidate_seconds+=row.get("proposal_seconds",sum(c.get("proposal_seconds",0.) for c in row.get("candidates",[])))
            forwards+=row["forwards"]; backwards+=row["backwards"]
            for candidate in row.get("candidates",[]):
                visited.update(candidate["axes"])
            accepted.update(row.get("accepted_axes",[]))
            log.write(json.dumps({"step":i+1,"batch":part.tolist(),**row},allow_nan=False)+"\n")
    state={"codes":legacy.old.snapshot(method,model,integer),"forwards":forwards,"backwards":backwards,
           "rng":{key:value.bit_generator.state for key,value in (("batch",batches),("candidate",rng),("choice",choices),("replay",replay))}}
    if field is not None:
        state["field"]={key:torch.from_numpy(value) for key,value in field.state_dict().items()}
    if compact:
        state["signal"]=torch.from_numpy(rolling)
    if historic:
        state["historic_batch_rng"]=old_batches.get_state()
    if optimizer is not None:
        state["optimizer"]=optimizer.state_dict()
        state["trainable"]=model.state_dict()
    torch.save(state,out/"end-state.pt")
    write_json(out/"probes.json",probe_rows)
    return {"dataset":task,"seed":seed,"method":method,"steps":steps,"forwards":forwards,"backwards":backwards,
            "validation":validation,"selected":selected,"elapsed_seconds":elapsed,"proposal_seconds":candidate_seconds,
            "diagnostic_forwards":extra,"checkpoint_sha256":sha256((out/"selected.pt").read_bytes()),
            "axes":sum(initial.get_parameter(name).numel() for name in scales),"observed_axes":len(visited),"accepted_axes":len(accepted),
            "field_bytes":None if field is None else field.state_bytes() if compact else field.bytes(),
            "M":field.learned_count if compact else None,"locked_probe_indices":locked_anchors.tolist()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--matrix",action="store_true")
    p.add_argument("--partial",action="store_true")
    p.add_argument("--tasks",nargs="+",choices=["D1","D2","D3","D4"])
    p.add_argument("--methods",nargs="+")
    p.add_argument("--steps",type=int)
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=p.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E525.json").read_text())
    settings=json.loads((ROOT/"configs/experiments/E505.json").read_text())|{k:plan[k] for k in (
        "pool_size","joint_width","state_budget","compact_ratio","scales")}
    learning=json.loads((ROOT/"configs/experiments/E501.json").read_text())
    ref=json.loads((ROOT/learning["reference_config"]).read_text())
    tasks=args.tasks or (["D3"] if args.smoke else plan["datasets"])
    seeds=args.seeds or ([plan["pilot_seed"]] if args.smoke or args.pilot else plan["seeds"])
    if args.smoke:
        plan["probe_count"]=4
    out=args.output_root/"E525"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":plan,"reference":ref,"learning":learning,"settings":settings,
                                 "seeds":seeds,"tasks":tasks,"arguments":vars(args)|{"output_root":str(args.output_root)}})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()}
    write_json(out/"metadata.json",meta)
    results=[]
    try:
        torch.set_num_threads(ref["cpu_threads"])
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*learning["int4_bounds"]).scales
        lattice,centers=lattice_for(legacy.old.Decoder(**ref["model"]),scales,args.matrix)
        write_json(out/"lattice.json",{"scales":lattice,"centers":centers,"bounds":learning["int4_bounds"]})
        for seed,task in itertools.product(seeds,tasks):
            torch.manual_seed(seed)
            initial=legacy.old.Decoder(**ref["model"])
            fixed={n:p.detach().clone() for n,p in initial.named_parameters() if n not in lattice}
            torch.save(fixed,out/f"seed-{seed}-fixed.pt")
            data,tags=dataset_set(task,learning,ref)
            if tags is not None:
                np.savez_compressed(out/f"{task}-data.npz",**{f"{k}_tokens":v.numpy() for k,v in data.items()},
                                    **{f"{k}_labels":v for k,v in tags.items()})
                frequencies={str(n):ngram(data["train"].numpy(),data["validation"].numpy(),tags["validation"],n,
                                           ref["model"]["vocab"],tags["train"][:,:,0]>0) for n in (1,2,4)}
                write_json(out/f"{task}-short-validation.json",frequencies)
            steps=args.steps or (4 if args.smoke else plan["pilot_steps"][task] if args.pilot else 512)
            methods=args.methods or (["qat","group-composed","compact-joint-gibbs","compact-joint-signal-staged-gibbs"]
                                      if args.smoke else plan["methods"]+(plan["context_methods"] if tags is not None else []))
            for method in methods:
                path=out/task/f"seed-{seed}"/method
                path.mkdir(parents=True)
                result=train(initial,lattice,centers,learning,ref,settings,plan,data,tags,task,seed,method,steps,path,args.partial,args.matrix)
                results.append(result)
                write_json(out/"summary.json",{"results":results,"test_evaluated":False})
                print(f"Completed {task} {seed} {method}",flush=True)
        meta["status"]="completed"
    except BaseException as err:
        meta.update(status="failed",error=repr(err))
        raise
    finally:
        meta["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
