"""Track retention and deformation range with an explicitly fixed field budget."""

import argparse
import copy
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
from experiments.E514.run import artificial_energy,difference,metrics,write_json
from experiments.E515.run import move
from experiments.E520.checkpoints import archive_digest
from experiments.E520.run import candidate_key
from experiments.E522.run import load_initial,real_data
from landscape.compact_field import CompactField
from landscape.joint_surface import JointSurface,Observation,directions
from landscape.learning import IntegerState


def field_at(kind,dim,seed,config):
    coeff=max(512,int(dim*config["compact_ratio"]))
    widths=config["bandwidths"] if kind in ("mixed","staged") else [config["bandwidths"][1]]*3
    if kind in ("reset","fixed","mixed","staged"):
        return CompactField(np.zeros(dim,dtype=np.int32),coeff,joint=False,seed=seed,bandwidths=widths)
    if kind=="center-full":
        return JointSurface(dim,additive="none",joint_width=.45,center_limit=config["observations"]+16)
    if kind=="center-phase7":
        return JointSurface(dim,additive="rbf",joint_width=.45,center_limit=512,max_bytes=8*2**20)
    fixed=CompactField(np.zeros(dim,dtype=np.int32),coeff,joint=False,seed=seed,bandwidths=widths)
    return JointSurface(dim,additive="none",joint_width=.45,
                        center_limit=2048,max_bytes=fixed.state_bytes())


def predict(model,rows):
    return np.array([model.predict_delta(row.base,row.axes,row.codes) for row in rows])


def progress(model,past,future):
    p=metrics(predict(model,past),np.array([r.delta for r in past]))
    f=metrics(predict(model,future),np.array([r.delta for r in future]))
    return {"past":p,"current":f,"bytes":model.state_bytes() if isinstance(model,CompactField) else model.bytes()}


def stage(n,total):
    return 0 if n<total/4 else 1 if n<total/2 else 2


def run_updates(config,observed,probes,seed,label,out):
    dim=len(observed[0].base)
    choices=["reset","center-capped","fixed","mixed","staged"]+(
        ["center-full"] if label["source"]=="synthetic" else ["center-phase7"])
    rows=[]
    for kind in choices:
        field=field_at(kind,dim,seed,config)
        initial_bytes=field.state_bytes() if isinstance(field,CompactField) else field.bytes()
        results=[]
        update_time=0.
        for n in range(len(observed)+1):
            if n in probes:
                results.append({"observations":n,"update_seconds":update_time,**progress(field,probes[0],probes[n])})
            if n==len(observed):
                break
            obs=observed[n]
            t=perf_counter()
            if kind=="reset":
                field.reset()
            if isinstance(field,CompactField):
                scale=stage(n,len(observed)) if kind=="staged" else None
                field.update(obs.base,obs.axes,obs.codes,obs.delta,scale=scale)
                if field.state_bytes()!=initial_bytes:
                    raise ValueError("Fixed field grew with observations")
            else:
                field.update(obs)
            update_time+=perf_counter()-t
        replay_equal=None
        state_file=out/(label["panel"]+"-"+kind+".npz")
        if isinstance(field,CompactField):
            np.savez_compressed(state_file,**field.state_dict())
            reloaded=field_at(kind,dim,seed,config)
            with np.load(state_file) as saved:
                reloaded.load_state_dict(dict(saved))
            future=observed[-1]
            replay_equal=bool(np.array_equal(predict(field,probes[0]),predict(reloaded,probes[0])))
            scale=stage(len(observed)-1,len(observed)) if kind=="staged" else None
            for model in (field,reloaded):
                model.update(future.base,future.axes,future.codes,future.delta,scale=scale)
            replay_equal &= bool(np.array_equal(field.coefficients,reloaded.coefficients))
            assert replay_equal
        rows.append(label|{"method":kind,"dimension":dim,"initial_bytes":initial_bytes,"resume_equal":replay_equal,
                           "trajectory":results})
    return rows


def synth(config,seed):
    rng=np.random.default_rng(seed+52300)
    dim=4
    optimum=rng.integers(0,16,dim,dtype=np.int8)
    latent=directions(dim,2,rng)
    def evaluate(rows):
        return artificial_energy(rows,optimum,latent,"strong")
    anchors=[rng.integers(0,16,dim,dtype=np.int8) for _ in range(4)]
    panels={}
    reserved=set()
    for stage_number,n in enumerate(config["budgets"]):
        base=anchors[stage_number]
        points=[]
        for _ in range(config["probe_count"]):
            cand=rng.integers(0,16,dim,dtype=np.int8)
            points.append(cand)
            reserved.add((base.tobytes(),cand.tobytes()))
        panels[n]=[difference(base,p,val-evaluate(base[None,:])[0])
                   for p,val in zip(points,evaluate(np.array(points)),strict=True)]
    seen=[]
    for i in range(config["observations"]):
        k=int(np.searchsorted(config["budgets"][1:],i,side="right"))
        base=anchors[k]
        while True:
            point=rng.integers(0,16,dim,dtype=np.int8)
            if (base.tobytes(),point.tobytes()) not in reserved:
                break
        seen.append(difference(base,point,evaluate(np.stack((base,point)))[1]-evaluate(base[None,:])[0]))
    return seen,panels


def real(config,archive,task,seed,checkpoint_seed,ref,learning,scales,regime):
    data=real_data(task,learning,ref)["train"]
    rng=np.random.default_rng([seed,int(task[-1])])
    idx=rng.choice(len(data),24,replace=False).reshape(3,8)
    train_fixed=data[idx[0]]
    probe=data[idx[1]]
    eligible=np.setdiff1d(np.arange(len(data)),idx.ravel())
    seen=[]
    probes={}
    logged_batches=[]
    forwards=0
    states={}
    for step in set(config["trajectory_steps"]):
        init,codes,_=load_initial(archive,task,checkpoint_seed,step,ref)
        states[step]=legacy.MutableCodes(IntegerState(copy.deepcopy(init),codes,scales,learning["int4_bounds"]))
    reserved_by_step={}
    holds={}
    for round_number,point in enumerate(config["budgets"]):
        step=config["trajectory_steps"][round_number]
        base=states[step].current.astype(np.int8)
        hold=[move(base,rng,1 if i%3==0 else 8 if i%3==1 else 64) for i in range(config["probe_count"])]
        holds[point]=hold
        reserved_by_step.setdefault(step,set()).update(candidate_key(a,q) for a,q in hold)
    for round_number,point in enumerate(config["budgets"]):
        step=config["trajectory_steps"][round_number]
        state=states[step]
        base=state.current.astype(np.int8)
        prev=0 if round_number==0 else config["budgets"][round_number-1]
        def measured(batch,proposals):
            nonlocal forwards
            anchor=float(legacy.old.token_loss(state.integer.model,batch))
            forwards+=1+len(proposals)
            return [Observation(base,a,q,state.evaluate(batch,(a,q))-anchor) for a,q in proposals]
        references=reserved_by_step[step]
        probes[point]=measured(train_fixed if regime=="fixed" else probe,holds[point])
        for i in range(prev,point,4):
            j=idx[0] if regime=="fixed" else rng.choice(eligible,8,replace=False)
            batch=data[j]
            proposals=[]
            for _ in range(min(4,point-i)):
                a,q=move(base,rng,config["axis_count"])
                while candidate_key(a,q) in references:
                    a,q=move(base,rng,config["axis_count"])
                proposals.append((a,q))
            seen.extend(measured(batch,proposals))
            logged_batches.append(j.tolist())
    return seen,probes,forwards,logged_batches


def save_panels(out,name,seen,probes):
    def small(row):
        return [row.axes.tolist(),row.codes.tolist(),row.delta]
    bases={id(r.base):r.base for r in [*seen,*[p for ps in probes.values() for p in ps]]}
    lookup={key:i for i,key in enumerate(bases)}
    data={"bases":[v.tolist() for v in bases.values()],"observed":[[lookup[id(r.base)],*small(r)] for r in seen],
          "probes":{n:[[lookup[id(r.base)],*small(r)] for r in rows] for n,rows in probes.items()}}
    write_json(out/(name+"-observations.json"),data)


def durable(config,out):
    rng=np.random.default_rng(523)
    field=field_at("staged",32,523,config)
    base=np.full(32,8,np.int8)
    before=field.state_bytes()
    for i in range(config["durability_observations"]):
        a,q=move(base,rng,8)
        field.update(base,a,q,float(np.mean((q.astype(float)-8)**2))/64,scale=stage(i,config["durability_observations"]))
        assert field.state_bytes()==before
    return {"observations":config["durability_observations"],"initial_bytes":before,"final_bytes":field.state_bytes()}


def visual(config,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    coords=np.array([(a,b) for a in range(16) for b in range(16)],dtype=np.int8)
    base=np.array([8,8],np.int8)
    candidate=np.array([10,10],np.int8)
    axes=np.arange(2)
    fig, panels=plt.subplots(1,3,figsize=(9,3),layout="constrained")
    values=[]
    for s in range(3):
        field=field_at("staged",2,523,config)
        field.update(base,axes,candidate,1.,scale=s)
        image=np.array([field.predict_delta(base,axes,c) for c in coords]).reshape(16,16)
        values.append(image)
    bound=max(np.abs(x).max() for x in values)
    for ax,x,title in zip(panels,values,("Wide","Medium","Local"),strict=True):
        im=ax.imshow(x,vmin=-bound,vmax=bound,cmap="coolwarm",origin="lower")
        ax.set(title=title,xlabel="Code 2",ylabel="Code 1")
    fig.colorbar(im,ax=panels,label="Change in predicted loss difference")
    fig.savefig(out/"deformation-ranges.png",dpi=175)
    plt.close(fig)
    distance=np.linalg.norm(coords-candidate,axis=1)
    return {name:[float(np.abs(x.ravel()[m]).mean()) for m in (distance<=3,(distance>3)&(distance<=6),distance>6)]
            for name,x in zip(("wide","medium","local"),values,strict=True)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--drive-root",required=True,type=Path)
    p.add_argument("--output-root",type=Path,default=ROOT/"runs")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--seeds",nargs="+",type=int)
    args=p.parse_args()
    config=json.loads((ROOT/"configs/experiments/E523.json").read_text())
    learning=json.loads((ROOT/"configs/experiments/E501.json").read_text())
    ref=json.loads((ROOT/learning["reference_config"]).read_text())
    seeds=args.seeds or ([config["pilot_seed"]] if args.pilot or args.smoke else config["seeds"])
    if args.smoke:
        config.update(budgets=[0,8,16,32],observations=32,durability_observations=128,real_datasets=["D3"])
    if args.pilot:
        config.update(budgets=[0,32,64,128],observations=128,durability_observations=512)
    out=args.output_root/"E523"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":config,"reference":ref,"learning":learning,"seeds":seeds})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()}
    write_json(out/"metadata.json",meta)
    results=[]
    try:
        torch.set_num_threads(ref["cpu_threads"])
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*learning["int4_bounds"]).scales
        check=durable(config,out)
        profile=visual(config,out)
        path=args.drive_root/"runs/E520"/config["source_archive"]
        assert archive_digest(path)==config["source_sha256"]
        with zipfile.ZipFile(path) as archive:
            for seed in seeds:
                seen,probes=synth(config,seed)
                label=f"synthetic-s{seed}"
                save_panels(out,label,seen,probes)
                results.extend(run_updates(config,seen,probes,seed,{"source":"synthetic","seed":seed,"panel":label},out))
                print(f"Completed {label}",flush=True)
                for d in config["real_datasets"]:
                    for regime in ("fixed","minibatch"):
                        seen,probes,count,batches=real(config,archive,d,seed,0 if args.pilot or args.smoke else seed,
                                                       ref,learning,scales,regime)
                        label=f"{d}-s{seed}-{regime}"
                        save_panels(out,label,seen,probes)
                        write_json(out/f"{label}-batches.json",batches)
                        results.extend(run_updates(config,seen,probes,seed,{"source":"transformer","dataset":d,
                            "regime":regime,"seed":seed,"panel":label,"forwards":count},out))
                        print(f"Completed {label}",flush=True)
                write_json(out/"summary.json",{"results":results,"durability":check,"distance_effect":profile})
        meta["status"]="completed"
    except BaseException as err:
        meta.update(status="failed",error=repr(err))
        raise
    finally:
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
