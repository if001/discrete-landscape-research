"""Assess centered sparse interactions on held-out contexts and live models."""

import argparse
import copy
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
sys.path.insert(0,str(ROOT))
from experiments.E505 import run as legacy
from experiments.E508.run import error_scores
from landscape.learning import IntegerState, datasets_for
from landscape.panels import sha256, write_json
from landscape.persistent_surface import RidgeStatistics


def encoding(points,pairs=()):
    points=np.asarray(points)
    axis=(points[:,:,None]==np.arange(1,3)).astype(float)-1/3
    bases=[np.ones((len(points),1)),axis.reshape(len(points),-1)]
    if pairs:
        left,right=np.asarray(pairs).T
        bases.append((axis[:,left,:,None]*axis[:,right,None,:]).reshape(len(points),-1))
    return np.column_stack(bases)


def fit_predict(x,train,y,ridge):
    fit=RidgeStatistics(x.shape[1],ridge)
    fit.add(x[train],y)
    return x@fit.coefficients(),fit.state_bytes


def offline(path,plan,smoke):
    if sha256(path.read_bytes())!=plan["e503_sha256"]:
        raise ValueError("E503 archive checksum mismatch")
    with zipfile.ZipFile(path) as z:
        records=json.loads(z.read(plan["e503_run"]+"/context-observations.json"))
    runs={}
    for row in records:
        key=row["condition"]
        if "held_out" in row:
            runs[key]=(row,[])
        else:
            runs[key][1].append(row)
    if smoke:
        runs=dict(list(runs.items())[:4])
    results=[]
    for label,(setup,rounds) in runs.items():
        d=len(setup["axes"])
        observed={}
        for row in rounds:
            for p,y in zip(row["points"],row["losses"],strict=True):
                observed[tuple(p)]=y
        prefix={tuple(p) for row in rounds[:len(rounds)//2] for p in row["points"]}
        held=[tuple(p) for p in setup["held_out"]]
        assert set(held).isdisjoint(observed)
        candidates=list(itertools.combinations(range(d),2))
        total=max(1,int(d*plan["reserve_pairs_per_axis"]))
        points=np.array([*observed,*held])
        train=np.arange(len(observed))
        tune=np.array([i for i,p in enumerate(observed) if p in prefix])
        y=np.asarray(list(observed.values()))-setup["origin_loss"]
        targets=np.asarray(setup["held_out_losses"])-setup["origin_loss"]
        delta=np.diff(targets.reshape(-1,2)).ravel()
        base=encoding(points)
        fit,_=fit_predict(base,tune,y[tune],plan["ridge"])
        residual=y[tune]-fit[tune]
        ranks=[]
        for pair in candidates:
            feature=encoding(points[tune],[pair])[:,-4:]
            score=float(np.linalg.norm(feature.T@residual)/(np.linalg.norm(feature)+1e-9))
            ranks.append((score,pair))
        choices={"additive":[],"adjacent":[(i,i+1) for i in range(0,d,2)][:total],
                 "structured":sorted(candidates,key=lambda x:(
                     setup["axes"][x[0]][0].rsplit(".",1)[0]!=setup["axes"][x[1]][0].rsplit(".",1)[0],
                     not all(i<4 for i in x),abs(x[0]-x[1]),x))[:total],
                 "residual":[pair for _,pair in sorted(ranks,reverse=True)[:total]]}
        for method,pairs in choices.items():
            start=perf_counter()
            x=encoding(points,pairs)
            prediction,bytes_used=fit_predict(x,train,y,plan["ridge"])
            cost=perf_counter()-start
            scores=error_scores(np.diff(prediction[len(observed):].reshape(-1,2)).ravel(),delta,1e-6)
            errors=prediction[len(observed):]-targets
            results.append({"condition":label,"dimension":d,"method":method,"pairs":pairs,"state_bytes":bytes_used,
                            "seconds":cost,"absolute_mae":float(np.abs(errors).mean()),**scores})
    return results


def offset_by_name(integer):
    return {name:int(start) for name,start in zip(integer.names,np.r_[0,integer.ends[:-1]],strict=True)}


def sampled_pairs(integer,kind,count,rng,ref):
    offsets=offset_by_name(integer)
    width=ref["model"]["width"]
    ff=ref["model"]["ff_width"]
    heads=ref["model"]["heads"]
    block=width//heads
    rows=set()
    while len(rows)<count:
        layer=int(rng.integers(ref["model"]["layers"]))
        prefix=f"blocks.{layer}."
        if kind=="random":
            pair=tuple(sorted(map(int,rng.choice(integer.ends[-1],2,replace=False))))
        elif kind=="cross_layer":
            i,j=map(int,rng.choice(ref["model"]["layers"],2,replace=False))
            pair=tuple(sorted(offsets[f"blocks.{layer_id}.linear1.weight"]+int(rng.integers(width*ff))
                              for layer_id in (i,j)))
        elif kind=="head":
            head=int(rng.integers(heads))*block
            start=offsets[prefix+"self_attn.in_proj_weight"]
            q=(head+int(rng.integers(block)))*width+int(rng.integers(width))
            k=(width+head+int(rng.integers(block)))*width+int(rng.integers(width))
            pair=(start+q,start+k)
        else:
            row=int(rng.integers(ff))
            start=offsets[prefix+"linear1.weight"]+row*width
            if kind=="neuron":
                pair=tuple(start+int(i) for i in sorted(rng.choice(width,2,replace=False)))
            else:
                other=offsets[prefix+"linear2.weight"]+int(rng.integers(width))*ff+row
                pair=(start+int(rng.integers(width)),other)
        rows.add(pair)
    return sorted(rows)


def live(plan, ref, data_config, checkpoint_roots, smoke):
    torch.set_num_threads(ref["cpu_threads"])
    torch.manual_seed(0)
    scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*data_config["int4_bounds"]).scales
    data={kind:datasets_for(kind,data_config,ref) for kind in data_config["datasets"]}
    kinds=("random","neuron","head","ffn_io","cross_layer")
    outcomes=[]
    forwards=0
    for seed in plan["seeds"]:
        torch.manual_seed(seed)
        reference=legacy.old.Decoder(**ref["model"])
        for dataset,splits in data.items():
            sample=torch.randperm(len(splits["train"]),generator=torch.Generator().manual_seed(51121+seed))[:8]
            batch=splits["train"][sample]
            for stage, directory in (("initial",None),*checkpoint_roots):
                if smoke and stage!="initial":
                    continue
                if directory is None:
                    _,integer,_=legacy.build_arm("rbf",reference,scales,{},data_config,ref)
                else:
                    path=next((p/dataset/f"seed-{seed}"/"rbf"/"selected.pt" for p in directory
                               if (p/dataset/f"seed-{seed}"/"rbf"/"selected.pt").is_file()),None)
                    if path is None:
                        raise ValueError(f"Missing E508 {stage} checkpoint for {seed}/{dataset}")
                    report=json.loads((path.parent/"result.json").read_text())
                    if sha256(path.read_bytes())!=report["checkpoint_sha256"]:
                        raise ValueError("Source checkpoint checksum mismatch")
                    model=copy.deepcopy(reference)
                    integer=IntegerState(model,torch.load(path,weights_only=True),scales,data_config["int4_bounds"])
                state=legacy.MutableCodes(integer)
                base=float(legacy.old.token_loss(integer.model,batch))
                forwards+=1
                for kind in kinds:
                    rng=np.random.default_rng(51100+seed)
                    pairs=sampled_pairs(integer,kind,plan["pairs_per_class"],rng,ref)
                    for pair in pairs:
                        axes=np.array(pair)
                        old=state.current[axes]
                        sign=np.where(old+plan["code_offset"]<state.levels,1,-1)
                        target=old+plan["code_offset"]*sign
                        both=state.evaluate(batch,(axes,target))
                        only_i=state.evaluate(batch,(axes[:1],target[:1]))
                        only_j=state.evaluate(batch,(axes[1:],target[1:]))
                        forwards+=3
                        outcomes.append({"dataset":dataset,"seed":seed,"stage":stage,"class":kind,
                                         "pair":list(pair),"old":old.tolist(),"new":target.tolist(),
                                         "train_probe_indices":sample.tolist(),
                                         "anchor":base,"loss_i":only_i,"loss_j":only_j,
                                         "loss_both":both,"interaction":both-only_i-only_j+base})
    return outcomes,forwards


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output-root",type=Path,default=ROOT/"runs")
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--middle",nargs="+",type=Path)
    p.add_argument("--late",nargs="+",type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E511.json").read_text())
    data=json.loads((ROOT/plan["e501_config"]).read_text())
    ref=json.loads((ROOT/data["reference_config"]).read_text())
    if args.smoke:
        plan.update(seeds=[0],pairs_per_class=2)
        data["datasets"]=["D1"]
    now=datetime.now(timezone.utc)
    out=args.output_root/"E511"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"experiment":plan,"base":data,"reference":ref,
                                  "middle":[x.name for x in args.middle or []],"late":[x.name for x in args.late or []]})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","numpy":np.__version__,"torch":torch.__version__,"platform":platform.platform(),
          "started_at":now.isoformat()}
    write_json(out/"metadata.json",meta)
    start=perf_counter()
    try:
        static=offline(args.archive,plan,args.smoke)
        cases=[(name,tmp) for name,tmp in (("middle",args.middle),("late",args.late)) if tmp]
        diagnostics,count=live(plan,ref,data,cases,args.smoke)
        write_json(out/"reserved.json",static)
        write_json(out/"interactions.json",diagnostics)
        write_json(out/"summary.json",{"reserved_rows":len(static),"live_rows":len(diagnostics),
                                       "forwards":count,"elapsed_seconds":perf_counter()-start})
        meta["status"]="completed"
    except BaseException as exc:
        meta.update(status="failed",error=repr(exc))
        raise
    finally:
        meta["ended_at"]=datetime.now(timezone.utc).isoformat()
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
