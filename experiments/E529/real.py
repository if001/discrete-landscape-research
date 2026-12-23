"""Compare projected and fixed-coefficient fields on archived Transformer anchors."""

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
from zipfile import ZipFile

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E520.checkpoints import archive_digest
from experiments.E522.run import real_panel,real_partitions,connection_pairs
from experiments.E525.run import dataset_set
from experiments.E526.replay import source_states
from experiments.E526.run import files,observe
from experiments.E529.run import quantify,RbfAdapter
from landscape.basis_field import BasisField
from landscape.compact_field import CompactField
from landscape.constraint_field import QuadraticConstraint
from landscape.directional_signal import direct_projection,linear_capture
from landscape.mixture_field import MixtureField
from landscape.panels import write_json


class LocalConstraintField:
    def __init__(self,model,state,batch,names,seed):
        self.parts=[]
        size=len(state.current)
        self.learned=np.zeros((len(names),size),dtype=np.float32)
        for j,name in enumerate(names):
            module=model.get_submodule(name)
            forward=linear_capture(model,batch,module)
            direction,projection=direct_projection(forward,batch[:,1:],.05,np.random.default_rng([seed,52923,j]))
            w=module.weight.detach().cpu().numpy()
            x=forward.inputs.cpu().numpy().reshape(-1,w.shape[1])
            h=forward.outputs.cpu().numpy().reshape(-1,w.shape[0])
            constraint=QuadraticConstraint(w.shape[1],w.shape[0])
            b=module.bias.detach().cpu().numpy() if module.bias is not None else 0.
            constraint.observe(x,h+direction.reshape(h.shape)-b)
            slot=state.integer.names.index(name+".weight")
            start=0 if slot==0 else state.integer.ends[slot-1]
            stop=state.integer.ends[slot]
            scale=state.integer.scales[name+".weight"]
            off=state.integer.centers.get(name+".weight",0.)
            vector=constraint.direction(w,1.).ravel()
            norm=np.linalg.norm(vector)
            if norm:
                self.learned[j,start:stop]=vector/norm
            self.parts.append((start,stop,w.shape,scale,off,constraint,projection))

    def predict_delta(self,base,axes,codes):
        energy=0.
        for start,stop,shape,scale,center,field,_ in self.parts:
            eligible=(axes>=start)&(axes<stop)
            if eligible.any():
                current=((base[start:stop].astype(float)-8)*scale+center).reshape(shape)
                replacement=current.copy()
                replacement.ravel()[axes[eligible]-start]=(codes[eligible].astype(float)-8)*scale+center
                old,new=field.energy(np.stack([current,replacement]))
                energy+=float(new-old)
        return energy

    @property
    def learned_count(self):
        return sum(f.gram.size+f.cross.size+1 for *_,f,_ in self.parts)

    def state_bytes(self):
        return sum(field.state_bytes()+proj.nbytes for *_,field,proj in self.parts)+self.learned.nbytes

    def state_dict(self):
        arrays={"directions":self.learned}
        for j,(*_,field,proj) in enumerate(self.parts):
            arrays.update({f"part{j}_{key}":value for key,value in field.state_dict().items()})
            arrays[f"part{j}_feedback"]=proj
        return arrays


def structured_directions(integer, rank):
    rows=[]
    for position in range(rank):
        groups=[]
        for name in integer.names:
            shape=integer.codes[name].shape
            if len(shape)==2:
                a=np.cos((position+1)*np.pi*(np.arange(shape[0])+.5)/shape[0])
                b=np.cos((position+2)*np.pi*(np.arange(shape[1])+.5)/shape[1])
                groups.append(np.outer(a,b).ravel())
            else:
                groups.append(np.cos((position+1)*np.pi*(np.arange(shape[0])+.5)/shape[0]))
        row=np.concatenate(groups)
        rows.append(row/np.linalg.norm(row))
    return np.asarray(rows,dtype=np.float32)


def compact_at_byte_limit(labels,limit,seed):
    edges=connection_pairs(int(labels.max())+1)
    example=CompactField(labels,256,seed=seed,edges=edges)
    fixed=example.state_bytes()-5*256
    capacity=(limit-fixed)//5
    if capacity<example.projection_features+3:
        return None
    return CompactField(labels,capacity,seed=seed,edges=edges)


def serialize_observations(observations):
    return [{"axes":r.axes.tolist(),"codes":r.codes.tolist(),"delta":r.delta} for r in observations]


def real_case(task,seed,step,state,base,train,transfer_rows,provenance,plan,learning,n_train,out):
    integer=state.integer
    base=base.astype(np.int8)
    state.set(np.arange(len(base)),base,accepted=True)
    rng=np.random.default_rng([seed,52901,step,ord(task[-1])])
    fit_rows,signal_rows=rng.choice(np.setdiff1d(np.arange(len(train)),transfer_rows),
                                   (2,learning["batch_size"]),replace=False)
    seen,held,interactions,forward=real_panel(state,train[fit_rows],{"observations":n_train,"reserved":plan["reserved"]},rng)
    fitting=[(r.axes,r.codes,r.delta) for r in seen]
    held_points=[(r.axes,r.codes,r.delta) for r in held]
    interaction=[[(r.axes,r.codes,r.delta) for r in group] for group in interactions]
    held_transfer=observe(state,train[transfer_rows],[(a,q,0.) for a,q,_ in held_points])
    partitions=real_partitions(integer,seed)
    z=np.random.default_rng([seed,52907]).choice([-1.,1.],size=(2,len(base))).astype(np.float32)/np.sqrt(len(base))
    constraint=LocalConstraintField(integer.model,state,train[signal_rows],("blocks.1.linear2","output"),seed)
    prior={
        "random":z,
        "structured":structured_directions(integer,2),
        "forward":constraint.learned,
        "shuffled-forward":constraint.learned[:,np.random.default_rng([seed,52908]).permutation(len(base))],
    }
    temp=float(np.std([r.delta for r in seen]))+.00001
    rng_mix=lambda:np.random.default_rng([seed,52910])
    methods={"F0-add":RbfAdapter(len(base)), "F0-joint":RbfAdapter(len(base),joint_width=4.,max_bytes=plan["state_cap_bytes"]),
             "F5-U3":constraint}
    for mode,p in prior.items():
        methods[f"F4-{mode}"]=BasisField(p)
    methods["F2"]=MixtureField(z,4,rng_mix(),temperature=temp,correlated=True)
    methods["F3"]=MixtureField(z,4,rng_mix(),temperature=temp,heterogenous=True)
    cap=max(m.state_bytes() for key,m in methods.items() if key.startswith(("F2","F3","F4")))
    for key,labels in partitions.items():
        if key=="F1":
            continue
        f=compact_at_byte_limit(labels,cap,seed)
        if f is not None:
            methods[f"{key}-matched-bytes"]=f
    for ratio in plan["real_capacity_ratios"]:
        for kind,labels in (("add",partitions["F1"]),("joint",partitions["F5"])):
            edges=connection_pairs(int(labels.max())+1) if kind=="joint" else ()
            methods[f"F1-{kind}-{ratio}"]=CompactField(labels,max(128,int(ratio*len(base))),
                                                      joint=kind=="joint",edges=edges,seed=seed)
    rows=[]
    for method,field in methods.items():
        row=quantify(field,base,fitting,held_points,interaction,method,train=method!="F5-U3")
        winner=int(np.argmin(row["prediction"]))
        row["held_transfer_delta"]=float(held_transfer[winner])
        row["held_transfer_regret"]=float(held_transfer[winner]-held_transfer.min())
        rows.append(row)
    case={"dataset":task,"seed":seed,"anchor_step":step,"axes":len(base),"observed":n_train,
          "forwards":forward+len(held_points)+1+2,"state_cap_matched":cap,"fit_rows":fit_rows.tolist(),
          "signal_rows":signal_rows.tolist(),"transfer_rows":transfer_rows,"provenance":provenance,
          "base":base.tolist(),"training":serialize_observations(seen),"held":serialize_observations(held),
          "held_transfer":held_transfer.tolist(),"quartets":[serialize_observations(group) for group in interactions],
          "results":rows}
    stem=f"{task}-{seed}-{step}-{len(base)}-{n_train}"
    write_json(out/f"{stem}.json",case)
    np.savez_compressed(out/f"{stem}-field.npz",**methods["F4-random"].state_dict())
    return {key:value for key,value in case.items() if key not in ("base","training","held","held_transfer","quartets","results")}|{
        "case":stem,"results":[{key:value for key,value in row.items() if key!="prediction"} for row in rows]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    parser.add_argument("--tasks",nargs="+",default=["D1","D2","D3","D4"])
    parser.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    parser.add_argument("--observations",type=int,default=128)
    parser.add_argument("--steps",nargs="+",type=int,default=[0,128,512])
    parser.add_argument("--matrix",action="store_true")
    args=parser.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E529.json").read_text())
    old,learning,ref,_=files()
    torch.set_num_threads(ref["cpu_threads"])
    out=args.output_root/"E529"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":plan,"reference":ref,"learning":learning,
                                 "arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}})
    metadata={"status":"running","device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),
              "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
    write_json(out/"metadata.json",metadata)
    try:
        rows=[]
        names=old["source_archives"]
        if args.matrix:
            source=("E525-phase7-reproduction-20261223T053845Z_03f7b968.zip",
                    "5822a3f6717da6de4d07fc1cf9ea436c3686aad747cd58a64330e3baff9d6b52")
            names={"d12":source,"d34":source}
        for group,(filename,digest) in names.items():
            selected=[task for task in args.tasks if (task in ("D1","D2"))==(group=="d12")]
            if not selected:
                continue
            path=args.drive_root/"runs"/"E525"/filename
            if archive_digest(path)!=digest:
                raise ValueError(f"E525 archive changed: {path}")
            with ZipFile(path) as archive:
                for task,seed in itertools.product(selected,args.seeds):
                    state,snapshots,transfer,_,provenance=source_states(archive,task,seed,old["source_method"],old["checkpoint_steps"])
                    train=dataset_set(task,learning,ref)[0]["train"]
                    for step in args.steps:
                        rows.append(real_case(task,seed,step,state,snapshots[step],train,transfer,provenance,plan,learning,
                                              args.observations,out))
                    write_json(out/"summary.json",rows)
                    print(f"Completed {task} {seed} real",flush=True)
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
