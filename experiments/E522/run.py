"""Compare compact fields on identical observations and in short closed loops."""

import argparse
import copy
import io
import itertools
import json
import platform
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))
from experiments.E505 import run as legacy
from experiments.E514.run import difference,metrics,synthetic_panel,write_json
from experiments.E515.run import move
from experiments.E520.checkpoints import archive_digest
from experiments.E520.run import candidate_key
from landscape.compact_field import CompactField
from landscape.context_data import generate
from landscape.energy_proposals import choose
from landscape.field_grouping import group_index,groups_for
from landscape.joint_surface import JointSurface,Observation
from landscape.learning import IntegerState,datasets_for


def connection_pairs(count):
    return [(i,i+1) for i in range(count-1)]


def make_field(method,partitions,ratio,seed,*,match_bytes=False):
    dim=len(next(iter(partitions.values())))
    labels=partitions.get(method,partitions["F5"])
    edges=connection_pairs(int(labels.max())+1) if method in ("F5","F6","dynamic","oracle") else ()
    dynamic=4 if method in ("dynamic","oracle") else 0
    width=dim if method=="oracle" else 16
    counted_directions=dynamic*width
    target=max(96,int(round(dim*ratio)))
    rank=2
    fixed=dict(seed=seed,joint=method!="F1",rank=rank,edges=edges,dynamic_slots=dynamic,direction_width=width)
    if match_bytes:
        # Include group mapping, scales, edges and reserved direction slots in the shared budget.
        cap=4*dim+5*target+1024
        probe=CompactField(labels,max(target,128),**fixed)
        overhead=probe.state_bytes()-5*len(probe.coefficients)
        target=(cap-overhead)//5
        return CompactField(labels,target,**fixed)
    minimum=(2*(int(labels.max())+1)+len(edges))*rank+2*dynamic+3 if method!="F1" else 3
    return CompactField(labels,max(minimum,target-counted_directions),**fixed)


def synthetic_partitions(dim,seed):
    labels=np.zeros(dim,np.int32)
    layers=np.arange(dim)//max(1,dim//2)
    groups=np.arange(dim)//max(1,dim//4)
    shuffled=np.random.default_rng(seed).permutation(groups)
    return {"F1":labels,"F2":labels,"F3":layers,"F4":groups,"F5":groups,"F6":shuffled}


def real_partitions(integer,seed):
    names=integer.names
    sizes=[integer.codes[key].numel() for key in names]
    grouped={partition:group_index(groups_for(names,sizes,partition),sum(sizes))
             for partition in ("global","layer","function")}
    return {"F1":grouped["global"],"F2":grouped["global"],"F3":grouped["layer"],
            "F4":grouped["function"],"F5":grouped["function"],
            "F6":np.random.default_rng(seed).permutation(grouped["function"])}


class LegacyAdditive:
    def __init__(self,n):
        self.model=JointSurface(n)
        self.learned_count=self.model.values.size

    def update(self,base,axes,codes,delta):
        return self.model.update(Observation(base,axes,codes,delta))

    def predict_delta(self,base,axes,codes):
        return self.model.predict_delta(base,axes,codes)

    def state_bytes(self):
        return self.model.bytes()

    def work_bytes(self):
        return 0


def new_field(method,partitions,ratio,seed,matched=False):
    return LegacyAdditive(len(partitions["F1"])) if method=="F0" else make_field(method,partitions,ratio,seed,match_bytes=matched)


def score(model,training,held,quartets,meta,method,state_file=None,latent=None):
    if method=="oracle":
        # Synthetic-only reference. Its dense true directions count towards capacity.
        field=model
        for i in range(min(len(field.active),latent.shape[1])):
            field.directions[i]=np.arange(len(field.axis_group))
            field.direction_values[i]=latent[:,i]
            field.active[i]=True
    t=perf_counter()
    for i,row in enumerate(training):
        if method=="dynamic" and i%16==0 and row.delta<0:
            model.add_direction(row.base,row.axes,row.codes)
        model.update(row.base,row.axes,row.codes,row.delta)
    update_seconds=perf_counter()-t
    t=perf_counter()
    estimates=[model.predict_delta(row.base,row.axes,row.codes) for row in held]
    actual=np.asarray([row.delta for row in held])
    interaction=[]
    for group in quartets:
        p=[model.predict_delta(row.base,row.axes,row.codes) for row in group]
        target=group[2].delta-group[0].delta-group[1].delta
        interaction.append(abs(p[2]-p[0]-p[1]-target))
    evaluation=perf_counter()-t
    if state_file is not None:
        np.savez_compressed(state_file,**model.state_dict())
    return meta | {"method":method,"M":model.learned_count,"state_bytes":model.state_bytes(),
                   "work_bytes":model.work_bytes(),"observations":len(training),"held":len(held),
                   "interaction_mae":float(np.mean(interaction)),"update_seconds":update_seconds,
                   "evaluation_seconds":evaluation,"active_directions":int(model.active.sum()) if hasattr(model,"active") else 0,
                   **metrics(np.asarray(estimates),actual)}


def real_data(task,learning,ref):
    if task in ("D1","D2"):
        return datasets_for(task,learning,ref)
    return {key:torch.from_numpy(values[0]) for key,values in generate(
        task,ref["data"],ref["model"]["context"],51353).items()}


def load_initial(archive,task,seed,step,ref):
    suffix=f"/{task}-s{seed}-step{step}/checkpoint.pt"
    member,=[n for n in archive.namelist() if n.endswith(suffix)]
    torch.manual_seed(seed)
    return legacy.old.Decoder(**ref["model"]),torch.load(io.BytesIO(archive.read(member)),weights_only=True),member


def real_panel(state,batch,config,rng):
    base=state.current.astype(np.int8)
    truth=lambda pair: state.evaluate(batch,pair)
    anchor=float(legacy.old.token_loss(state.integer.model,batch))
    groups=groups_for(state.integer.names,[state.integer.codes[key].numel() for key in state.integer.names],"function")
    arrays=list(groups.values())
    used=set()
    def generate_candidate(i):
        while True:
            if i%4==0:
                subgroup=rng.choice(len(arrays))
                region=arrays[subgroup]
                a,q=move(base[region],rng,min(32,len(region)))
                axes=region[a]
            elif i%4==1:
                groups_chosen=rng.choice(len(arrays),2,replace=False)
                region=np.concatenate([arrays[x] for x in groups_chosen])
                a,q=move(base[region],rng,min(64,len(region)))
                axes=region[a]
            else:
                axes,q=move(base,rng,1 if i%4==2 else 128)
            key=candidate_key(axes,q)
            if key not in used:
                used.add(key)
                return Observation(base,axes,q,truth((axes,q))-anchor)
    count=config["observations"]+config["reserved"]
    panels=[generate_candidate(i) for i in range(count)]
    quartets=[]
    for _ in range(8 if count>32 else 2):
        shifts=[]
        for j in rng.choice(len(arrays),2,replace=False):
            region=arrays[j]
            a,q=move(base[region],rng,min(16,len(region)))
            shifts.append((region[a],q))
        shifts.append(tuple(np.concatenate(v) for v in zip(*shifts,strict=True)))
        quartets.append([Observation(base,a,q,truth((a,q))-anchor) for a,q in shifts])
    return panels[:config["observations"]],panels[config["observations"]:],quartets,1+count+3*len(quartets)


def dynamic_move(field,base,rng):
    if not field.active.any():
        return move(base,rng,32)
    slot=int(rng.choice(np.flatnonzero(field.active)))
    mask=field.directions[slot]>=0
    axes=field.directions[slot,mask].astype(np.intp)
    weights=field.direction_values[slot,mask]
    sign=1 if rng.integers(2) else -1
    q=np.clip(base[axes]+sign*2*np.sign(weights),0,15).astype(np.int8)
    differ=q!=base[axes]
    return (axes[differ],q[differ]) if differ.any() else move(base,rng,32)


def closed_loop(init,codes,scales,learning,data,seed,steps,axes_config):
    out=[]
    for mode in ("random","dynamic"):
        integer=IntegerState(copy.deepcopy(init),codes,scales,learning["int4_bounds"])
        state=legacy.MutableCodes(integer)
        field=make_field("dynamic",axes_config,.1,seed)
        rng=np.random.default_rng(seed+52296)
        batch_rng=np.random.default_rng(seed+52297)
        history=[]
        for i in range(steps):
            base=state.current.astype(np.int8)
            b=data["train"][batch_rng.choice(len(data["train"]),learning["batch_size"],replace=False)]
            anchor=float(legacy.old.token_loss(integer.model,b))
            pool=[move(base,rng,32) if j%2==0 or mode=="random" else dynamic_move(field,base,rng) for j in range(12)]
            values=np.array([field.predict_delta(base,*row) for row in pool])
            # Deduplicate proposed moves before any budgeted model evaluation.
            unique={}
            for index,(a,q) in enumerate(pool):
                unique.setdefault(candidate_key(a,q),index)
            idx=np.asarray(list(unique.values()))
            chosen=idx[choose(values[idx],4,"gibbs",rng)]
            measured=[]
            for j in chosen:
                a,q=pool[j]
                delta=state.evaluate(b,(a,q))-anchor
                field.update(base,a,q,delta)
                measured.append((a,q,delta))
            a,q,delta=min(measured,key=lambda item:item[2])
            if delta<0:
                if i%4==0:
                    field.add_direction(base,a,q)
                state.set(a,q,accepted=True)
            history.append({"best_delta":delta,"l0":len(a),"moves":[[a.tolist(),q.tolist(),d] for a,q,d in measured]})
        valid=legacy.old.metrics(integer.model,data["validation"],learning["batch_size"])
        out.append({"mode":mode,"validation_nll":valid["nll"],"steps":steps,"forwards":steps*5,
                    "state_bytes":field.state_bytes(),"directions":int(field.active.sum()),"history":history})
    return out


def settings(config,dim,smoke):
    ratios=[.1] if smoke else config["ratios"]
    variants=[(m,r,False) for m in ("F1","F2","F3","F4","F5","F6") for r in ratios]
    if not smoke:
        variants.extend((m,r,True) for m in ("F1","F2","F3","F4","F5","F6") for r in config["matched_byte_ratios"])
        variants.append(("dynamic",.5,False))
        if dim<=256:
            variants.append(("oracle",8.,False))
    return [("F0",1.,False),*variants]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--drive-root",required=True,type=Path)
    p.add_argument("--output-root",type=Path,default=ROOT/"runs")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+")
    args=p.parse_args()
    config=json.loads((ROOT/"configs/experiments/E522.json").read_text())
    learning=json.loads((ROOT/"configs/experiments/E501.json").read_text())
    ref=json.loads((ROOT/learning["reference_config"]).read_text())
    seeds=args.seeds or ([config["pilot_seed"]] if args.smoke or args.pilot else config["seeds"])
    if args.smoke:
        config.update(synthetic_dimensions=[2],real_tasks=["D3"],observations=8,reserved=8,closed_steps=2)
    out=args.output_root/"E522"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":config,"learning":learning,"reference":ref,"seeds":seeds})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()}
    write_json(out/"metadata.json",meta)
    results=[]
    closed=[]
    try:
        torch.set_num_threads(ref["cpu_threads"])
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*learning["int4_bounds"]).scales
        for seed,dim,regime in itertools.product(seeds,config["synthetic_dimensions"],("additive","weak","strong")):
            base,x,y,h,t,quad,labels,latent=synthetic_panel(dim,np.random.default_rng([seed,dim]),32,
                                                          32 if dim<=4 else config["observations"],regime)
            train=[difference(base,p,v) for p,v in zip(x,y,strict=True)]
            held=[difference(base,p,v) for p,v in zip(h,t,strict=True)]
            quartets=[[difference(q[0],point,val-label[0]) for point,val in zip(q[1:],label[1:],strict=True)]
                      for q,label in zip(quad,labels,strict=True)]
            partitions=synthetic_partitions(dim,seed)
            for method,ratio,match in settings(config,dim,args.smoke):
                f=new_field(method,partitions,ratio,seed,match)
                results.append(score(f,train,held,quartets,{"seed":seed,"dimension":dim,"regime":regime,
                            "ratio":ratio,"matched_bytes":match,"source":"synthetic"},method,latent=latent))
            write_json(out/"summary.json",{"results":results,"closed":closed})
            print(f"Completed synthetic {seed} {dim} {regime}",flush=True)
        src=args.drive_root/"runs/E520"/config["source_archive"]
        assert archive_digest(src)==config["source_sha256"]
        with zipfile.ZipFile(src) as archive:
            for seed,task in itertools.product(seeds,config["real_tasks"]):
                init,codes,member=load_initial(archive,task,0 if args.smoke or args.pilot else seed,
                                               config["real_checkpoint_step"],ref)
                integer=IntegerState(copy.deepcopy(init),codes,scales,learning["int4_bounds"])
                data=real_data(task,learning,ref)
                rng=np.random.default_rng([seed,int(task[-1])])
                ids=rng.choice(len(data["train"]),learning["batch_size"],replace=False)
                state=legacy.MutableCodes(integer)
                train,held,quads,count=real_panel(state,data["train"][ids],config,rng)
                panel={"train":[[r.axes.tolist(),r.codes.tolist(),r.delta] for r in train],
                       "held":[[r.axes.tolist(),r.codes.tolist(),r.delta] for r in held],"baseline_codes":state.current.tolist(),
                       "quartets":[[[r.axes.tolist(),r.codes.tolist(),r.delta] for r in q] for q in quads],"batch":ids.tolist()}
                write_json(out/f"{task}-s{seed}-panel.json",panel)
                partitions=real_partitions(integer,seed)
                size=len(state.current)
                for method,ratio,match in settings(config,size,args.smoke):
                    field=new_field(method,partitions,ratio,seed,match)
                    label={"seed":seed,"dimension":size,"dataset":task,"checkpoint":member,"ratio":ratio,
                           "matched_bytes":match,"source":"real","forwards":count}
                    results.append(score(field,train,held,quads,label,method))
                for row in closed_loop(init,codes,scales,learning,data,seed,config["closed_steps"],partitions):
                    closed.append(row|{"seed":seed,"dataset":task})
                write_json(out/"summary.json",{"results":results,"closed":closed})
                print(f"Completed real {seed} {task}",flush=True)
        meta["status"]="completed"
    except BaseException as err:
        meta.update(status="failed",error=repr(err))
        raise
    finally:
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
