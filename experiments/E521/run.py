"""Assess forward-derived deformation gates and candidate choices on disjoint batches."""

import argparse
import copy
import io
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
from experiments.E514.run import metrics,write_json
from experiments.E515.run import move
from experiments.E519.groups import rule_mask
from experiments.E520.checkpoints import archive_digest
from experiments.E520.run import candidate_key
from landscape.context_data import generate
from landscape.deformation_signal import capture,local_features,scaled_gate
from landscape.energy_proposals import choose
from landscape.field_grouping import groups_for,group_index
from landscape.joint_surface import JointSurface
from landscape.learning import IntegerState,datasets_for


def mask_for(task,batch):
    if task in ("D3","D4"):
        return rule_mask(batch,task)
    if task=="D1":
        return batch[:,1:]<16
    return ((batch[:,1:]-batch[:,:-1])%32)==3


def counterfactual_pair(task, tokens, tags, rng, forbidden):
    for i in rng.permutation(len(tokens)):
        positions=np.flatnonzero(tags[i,:,0]>=4)
        for target in positions:
            source=target-tags[i,target,0]
            before=tokens[i]
            last=int(before[target])
            for shift in rng.permutation(np.arange(1,4 if task=="D3" else 8)):
                after=before.copy()
                if task=="D3":
                    after[source]=(after[source]+shift)%4
                    after[target]=after[source]+4
                else:
                    start=source
                    while before[start]!=16:
                        start-=1
                    after[source]=(after[source]+shift)%8
                    after[target]=after[source]
                    positions_by_key={int(after[k]):k+1 for k in (start+1,start+3)}
                    first,second=(int(after[positions_by_key[k]]) for k in (20,21))
                    if (second-first)%8 not in (0,1,2,3,5,6):
                        continue
                if after[target]!=last and tuple(after) not in forbidden:
                    return before,after,int(target)
    raise ValueError("No valid train-only counterfactual pair")


def observations(state,batch,task,groups,proposals,base_result=None):
    anchor=base_result or capture(state.integer.model,batch,task,mask_for(task,batch),groups)
    results=[]
    for axes,codes in proposals:
        state.set(axes,codes)
        try:
            out=capture(state.integer.model,batch,task,mask_for(task,batch),groups)
        finally:
            state.set(axes,state.current[axes])
        local,inputs=local_features(anchor,out,groups)
        results.append({"delta":out.loss-anchor.loss,"token_rms":float(np.sqrt(np.mean((out.token_loss-anchor.token_loss)**2))),
                        "rule_delta":out.rule_loss[1]-anchor.rule_loss[1],
                        "conditional":out.conditional_nll-anchor.conditional_nll,
                        "mass":out.coverage_nll-anchor.coverage_nll,"margin":float(np.mean(out.margin-anchor.margin)),
                        "local":local.tolist(),"input_shift":inputs.tolist()})
    return results,anchor


def proposals_for(base,groups,count,rng,axes,priorities=None,used=None):
    used=set() if used is None else set(used)
    outputs=[]
    for n in range(count):
        while True:
            if n%3==2:
                a,q=move(base,rng,axes)
            else:
                k=1 if n%3==0 else 2
                selected=rng.choice(len(groups),k,replace=False,p=priorities)
                subset=np.concatenate([groups[j] for j in selected])
                local,q=move(base[subset],rng,min(axes,len(subset)))
                a=subset[local]
            key=candidate_key(a,q)
            if key not in used:
                used.add(key)
                outputs.append((a,q))
                break
    return outputs


def feature_gates(row,grouping,axes,signal,dataset,rng):
    selected=np.unique(grouping[axes])
    levels=np.asarray(row["local"])
    if signal=="shuffle":
        levels=levels[rng.permutation(len(levels))]
    strength_scale=1.
    if signal in ("S1","S2"):
        strength=abs(row["rule_delta"]) if signal=="S1" else (
            abs(row["conditional"])+abs(row["mass"]) if dataset in ("D3","D4") else abs(row["margin"]))
        relative=strength/max(abs(row["delta"]),1e-6)
        strength_scale=relative/(1+relative)
    if signal=="S0":
        return np.ones(len(axes)),np.ones(len(levels))
    return 1.+(scaled_gate(grouping[axes],levels)-1.)*strength_scale,levels*strength_scale


def update(field,base,axes,codes,delta,gate):
    old=base[axes]
    norm=np.sum(gate*(2.-2.*field.kernel[old,codes]))
    error=delta-field.predict_delta(base,axes,codes)
    amount=field.rate*error/(norm+field.damping)
    field.values[axes]+=amount*gate[:,None]*(field.kernel[codes]-field.kernel[old])
    return error


def experiment(state,task,tokens,seeds,config):
    rng=np.random.default_rng(seeds)
    base=state.current.astype(np.int8)
    groups=groups_for(state.integer.names,[state.integer.codes[n].numel() for n in state.integer.names],"function")
    grouping=group_index(groups,len(base))
    arrays=list(groups.values())
    idx=rng.choice(len(tokens),24,replace=False).reshape(3,8)
    fit,eval_batch,transfer=[tokens[i] for i in idx]
    training=proposals_for(base,arrays,config["observation_count"],rng,config["axis_count"])
    records,fit_base=observations(state,fit,task,groups,training)
    held=proposals_for(base,arrays,config["pool_count"],np.random.default_rng([*seeds,5215]),config["axis_count"],
                       used=[candidate_key(a,q) for a,q in training])
    source,source_base=observations(state,eval_batch,task,groups,held)
    target,target_base=observations(state,transfer,task,groups,held)
    results={}
    for signal in config["signals"]:
        gate_rng=np.random.default_rng([*seeds,5214])
        gates=[feature_gates(r,grouping,axes,signal,task,gate_rng) for r,(axes,_) in zip(records,training,strict=True)]
        scores=np.mean([np.array([abs(influences[i]) if (grouping[a]==i).any() else 0.
                                   for i in range(len(groups))])
                        for (_,influences),(a,_) in zip(gates,training,strict=True)],axis=0)
        if signal=="S0":
            weights=None
        else:
            weights=.5/len(scores)+.5*(scores/max(scores.sum(),1e-15))
            weights=weights/weights.sum()
        proposals=held if signal=="S0" else proposals_for(
            base,arrays,config["pool_count"],np.random.default_rng([*seeds,5215]),config["axis_count"],priorities=weights,
            used=[candidate_key(a,q) for a,q in training])
        proposed,proposed_transfer=(source,target) if signal=="S0" else (
            observations(state,eval_batch,task,groups,proposals,source_base)[0],
            observations(state,transfer,task,groups,proposals,target_base)[0])
        case={}
        for control,pool,truth,other,use_gate in (
            ("update",held,source,target,True),("proposal",proposals,proposed,proposed_transfer,False),
            ("both",proposals,proposed,proposed_transfer,True)):
            field=JointSurface(len(base))
            for (a,q),r,(g,_) in zip(training,records,gates,strict=True):
                update(field,base,a,q,r["delta"],g if use_gate else np.ones(len(a)))
            pred=np.array([field.predict_delta(base,*candidate) for candidate in pool])
            actual=np.array([row["delta"] for row in truth])
            next_delta=np.array([row["delta"] for row in other])
            valid=np.asarray(choose(pred,4,"minimum",rng))
            best=int(valid[np.argmin(actual[valid])])
            case[control]={**metrics(pred,actual),"selected_regret":float(actual[best]-actual.min()),
                           "transfer_delta":float(next_delta[best]),"improvement_rate":float(np.mean(actual<0)),
                           "pool_best_delta":float(actual.min()),"scores":pred.tolist(),
                           "state_bytes":field.bytes()}
        results[signal]={"cases":case,"priorities":None if weights is None else weights.tolist(),
                         "proposals":[[a.tolist(),q.tolist()] for a,q in proposals],"measured":proposed,
                         "transfer":proposed_transfer}
    return {"groups":list(groups),"fit_indices":idx[0].tolist(),"source_indices":idx[1].tolist(),
            "transfer_indices":idx[2].tolist(),"fit":records,"fit_moves":[[a.tolist(),q.tolist()] for a,q in training],
            "signals":results,"forwards":3+len(training)+2*len(held)+2*config["pool_count"]*(len(config["signals"])-1)}


@torch.no_grad()
def counter_test(state,task,split,seed):
    tokens,tags=split["train"]
    forbidden={tuple(row) for key in ("validation","test") for row in split[key][0]}
    passed=[]
    for idx in range(16):
        before,after,position=counterfactual_pair(task,tokens,tags,np.random.default_rng([seed,idx]),forbidden)
        batch=torch.from_numpy(np.stack((before,after)))
        scores=state.integer.model(batch[:,:-1])[:,position-1]
        lo,hi=(4,8) if task=="D3" else (0,8)
        old,new=before[position],after[position]
        logits_delta=float((scores[1,new]-scores[1,old])-(scores[0,new]-scores[0,old]))
        result={"position":position,"followed":int(scores[1,lo:hi].argmax())+lo==new,
                "relative_margin_change":logits_delta,"old":int(old),"new":int(new),
                "before":before.tolist(),"after":after.tolist()}
        passed.append(result)
    return passed


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--drive-root",type=Path,required=True)
    p.add_argument("--output-root",type=Path,default=ROOT/"runs")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--seeds",nargs="+",type=int)
    args=p.parse_args()
    config=json.loads((ROOT/"configs/experiments/E521.json").read_text())
    learning=json.loads((ROOT/"configs/experiments/E501.json").read_text())
    ref=json.loads((ROOT/learning["reference_config"]).read_text())
    if args.smoke:
        config.update(observation_count=8,pool_count=8,datasets=["D3","D4"])
    seeds=args.seeds or ([config["pilot_seed"]] if args.smoke or args.pilot else config["seeds"])
    out=args.output_root/"E521"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":config,"model":ref,"learning":learning,"seeds":seeds})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()}
    rows=[]
    write_json(out/"metadata.json",meta)
    try:
        torch.set_num_threads(ref["cpu_threads"])
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*learning["int4_bounds"]).scales
        source=args.drive_root/"runs/E520"/config["source_archive"]
        assert archive_digest(source)==config["source_sha256"]
        with zipfile.ZipFile(source) as archive:
            for seed in seeds:
                checkpoint_seed=0 if args.smoke or args.pilot else seed
                for task in config["datasets"]:
                    key=f"/{task}-s{checkpoint_seed}-step{config['checkpoint_step']}/checkpoint.pt"
                    member,=[n for n in archive.namelist() if n.endswith(key)]
                    codes=torch.load(io.BytesIO(archive.read(member)),weights_only=True)
                    torch.manual_seed(checkpoint_seed)
                    initial=legacy.old.Decoder(**ref["model"])
                    integer=IntegerState(copy.deepcopy(initial),codes,scales,learning["int4_bounds"])
                    state=legacy.MutableCodes(integer)
                    split=generate(task,ref["data"],ref["model"]["context"],51353) if task in ("D3","D4") else None
                    data=torch.from_numpy(split["train"][0]) if split else datasets_for(task,learning,ref)["train"]
                    row=experiment(state,task,data,[seed,int(task[-1])],config)
                    if split:
                        row["counterfactual"]=counter_test(state,task,split,seed)
                        row["counterfactual_forwards"]=len(row["counterfactual"])
                    rows.append(row|{"dataset":task,"seed":seed,"checkpoint":member})
                    write_json(out/"summary.json",rows)
                    print(f"Completed {task} {seed}",flush=True)
        meta["status"]="completed"
    except BaseException as err:
        meta.update(status="failed",error=repr(err))
        raise
    finally:
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
