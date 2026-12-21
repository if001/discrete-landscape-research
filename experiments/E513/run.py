"""Use contextual next-token targets to verify what a trained model learned."""

import argparse
import copy
import itertools
import json
import os
import platform
import resource
import subprocess
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.E505 import run as legacy
from experiments.E508.run import train_case
from experiments.E510.run import surface as e510_surface
from landscape.context_data import generate
from landscape.learning import IntegerState
from landscape.observation_policy import policy_step
from landscape.panels import write_json


def scoped_metrics(loss, matches, tags):
    distance,depth=np.moveaxis(tags,-1,0)
    mask=distance>0
    def score(positions):
        return {"tokens":int(positions.sum()),"nll":float(loss[positions].mean()),"accuracy":float(matches[positions].mean())}
    groups={str(k):score(distance==k) for k in np.unique(distance[mask])}
    by_depth={str(k):score(mask&(depth==k)) for k in np.unique(depth[mask])}
    return {"all":score(np.ones_like(mask,dtype=bool)),"dependent":score(mask),
            "distance":groups,"depth":by_depth,"distance_ge_4":score(distance>=4) if (distance>=4).any() else None}


def ngram(training,rows,flags,width,vocab,training_mask=None):
    counts=defaultdict(lambda:np.zeros(vocab))
    for b,row in enumerate(training):
        for i in range(1,len(row)):
            if training_mask is None or training_mask[b,i]:
                counts[tuple(row[max(0,i-width):i])][row[i]]+=1
    targets=training[:,1:].ravel() if training_mask is None else training[training_mask]
    marginal=np.bincount(targets,minlength=vocab)+.5
    marginal=marginal/marginal.sum()
    loss=np.empty(rows[:,1:].shape)
    matches=np.zeros(rows[:,1:].shape,dtype=bool)
    for j,row in enumerate(rows):
        for i in range(1,len(row)):
            prior=counts.get(tuple(row[max(0,i-width):i]))
            p=(prior+.5*marginal)/(prior.sum()+.5) if prior is not None else marginal
            loss[j,i-1]=-np.log(p[row[i]])
            matches[j,i-1]=np.argmax(p)==row[i]
    return scoped_metrics(loss,matches,flags[:,1:])


@torch.no_grad()
def targeted(model,rows,flags,batch_size):
    model.eval()
    losses,matches=[],[]
    for batch in rows.split(batch_size):
        scores=model(batch[:,:-1])
        labels=batch[:,1:]
        losses.append(F.cross_entropy(scores.transpose(1,2),labels,reduction="none").numpy())
        matches.append((scores.argmax(-1)==labels).numpy())
    return scoped_metrics(np.concatenate(losses),np.concatenate(matches),flags[:,1:])


def surface(method,axes,settings):
    if method=="uniform":
        return None
    return e510_surface(method,axes,settings)


def steps(legacy,state,surface,method,batch,rng,replay,settings):
    if method=="uniform":
        return legacy.landscape_step(state,None,128,batch,rng,replay,settings,False,False)
    return policy_step(legacy,state,surface,method,batch,rng,replay,settings)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    parser.add_argument("--steps",type=int,default=512)
    parser.add_argument("--methods",nargs="+")
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E513.json").read_text())
    settings=json.loads((ROOT/plan["e505_config"]).read_text())
    config=json.loads((ROOT/plan["e501_config"]).read_text())
    ref=json.loads((ROOT/config["reference_config"]).read_text())
    methods=args.methods or (plan["pilot_methods"] if args.pilot else plan["main_methods"])
    if args.smoke:
        args.steps=4
        config["seeds"]=[0]
        plan["probe_count"]=2
        methods=["fp32","qat","rbf","uniform","linear-128-4"]
    elif args.seeds:
        config["seeds"]=args.seeds
    elif args.pilot:
        config["seeds"]=[0]
    vocab=ref["model"]["vocab"]
    context=ref["model"]["context"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    sizes={k:ref["data"][k] for k in ("train","validation","test")}
    datasets={name:generate(name,sizes,context,plan["data_seed"]) for name in plan["datasets"]}
    torch.manual_seed(0)
    scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*config["int4_bounds"]).scales
    now=datetime.now(timezone.utc)
    out=args.output_root/"E513"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":plan,"base":config,"reference":ref,"settings":settings,
                                  "methods":methods,"steps":args.steps})
    write_json(out/"lattice.json",{"scales":scales,"bounds":config["int4_bounds"]})
    meta={"status":"running","started_at":now.isoformat(),
          "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","numpy":np.__version__,"torch":torch.__version__,"platform":platform.platform(),
          "affinity":sorted(os.sched_getaffinity(0))}
    write_json(out/"metadata.json",meta)
    start=perf_counter()
    rows=[]
    try:
        controls={}
        for name,splits in datasets.items():
            controls[name]={}
            np.savez_compressed(out/(name+"-data.npz"),**{k+suffix:items[i] for k,items in splits.items()
                                                        for i,suffix in enumerate(("_tokens","_labels"))})
            for width in plan["ngram_contexts"]:
                controls[name][str(width)]={
                    key: {"all_token_fit":ngram(splits["train"][0],*splits[key],width,vocab),
                          "dependent_fit":ngram(splits["train"][0],*splits[key],width,vocab,
                                                splits["train"][1][:,:,0]>0)}
                    for key in ("validation","test")
                }
        write_json(out/"short-context.json",controls)
        for seed in config["seeds"]:
            torch.manual_seed(seed)
            initial=legacy.old.Decoder(**ref["model"])
            torch.save({n:p.detach().clone() for n,p in initial.named_parameters() if n not in scales},
                       out/f"seed-{seed}-fixed.pt")
            for kind,method in itertools.product(datasets,methods):
                tensors={key:torch.from_numpy(value[0]) for key,value in datasets[kind].items()}
                case=out/kind/f"seed-{seed}"/method
                row=train_case(plan,settings,ref,config,initial,scales,tensors,seed,kind,method,args.steps,
                               case,False,factory=surface,stepper=steps)
                state=torch.load(case/"selected.pt",weights_only=True)
                if method=="fp32":
                    model=copy.deepcopy(initial)
                    model.load_state_dict(state)
                else:
                    model=IntegerState(copy.deepcopy(initial),state,scales,config["int4_bounds"]).model
                batch=config["batch_size"]
                detailed={key:targeted(model,tensors[key],datasets[kind][key][1],batch) for key in ("validation","test")}
                row["context_metrics"]=detailed
                row["context_eval_forwards"]=sum((len(tensors[key])+batch-1)//batch for key in detailed)
                write_json(case/"result.json",row)
                rows.append(row)
                print(f"Completed {kind} seed {seed} {method}",flush=True)
        write_json(out/"summary.json",{"results":rows,"elapsed_seconds":perf_counter()-start,
                                       "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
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
