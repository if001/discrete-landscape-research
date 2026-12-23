"""Replay matched budgets and evaluate E531 after validation-only selection."""

import argparse
import gzip
import json
import sys
import uuid
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E505 import run as legacy
from experiments.E513.probe_choices import diagnose
from experiments.E513.run import ngram,targeted
from experiments.E514.run import metrics
from experiments.E525.run import dataset_set,init_compact,lattice_for
from experiments.E525.verify import locked_pairs,pair_following
from experiments.E526.run import files,observe,scores
from experiments.E529.closed import candidates
from experiments.E529.real import structured_directions
from experiments.E531.run import constraints_delta,output_coords,query_cost
from landscape.basis_field import BasisField
from landscape.constraint_field import QuadraticConstraint
from landscape.field_grouping import groups_for
from landscape.learning import IntegerState
from landscape.panels import sha256,write_json


@torch.no_grad()
def context_for(task,model,data,tags,batch_size,pairs):
    bounds=(4,8) if task=="D3" else (0,8)
    return {"context":targeted(model,data,tags,batch_size),"choices":diagnose(model,data,tags,bounds,batch_size),
            "paired_reference":pair_following(model,pairs,bounds,batch_size)}


def probe_field(row,state_data,initial,scales,centers,bounds,training,settings,plan):
    field_data=state_data["field"]
    method=row["method"]
    if method not in ("phase8","matched-field","direction-field","direction-greedy","direction-combined") or field_data is None:
        return None
    from copy import deepcopy
    integer=IntegerState(deepcopy(initial),state_data["codes"],scales,bounds,centers)
    state=legacy.MutableCodes(integer)
    if row["field_variant"]=="basis" and method!="phase8":
        field=BasisField(structured_directions(integer,2))
    else:
        _,_,_,default=files()
        use=default if method=="phase8" else settings|{"compact_ratio":plan["compact_ratio"]}
        field=init_compact("compact-joint-gibbs",integer,use,row["seed"])[0]
    field.load_state_dict({k:v.numpy() for k,v in field_data.items()})
    groups=groups_for(integer.names,[integer.codes[n].numel() for n in integer.names],"function")
    base=state.current.astype(np.int8)
    moves=candidates(base,list(groups.values()),np.random.default_rng([row["seed"],53191]))
    held=observe(state,training[row["reserved"]],moves)
    prediction=scores(field,base,moves)
    if method=="direction-combined":
        head=integer.model.output
        constraint=QuadraticConstraint(head.in_features,head.out_features,diagonal=True)
        constraint.load_state_dict({k:v.numpy() for k,v in state_data["constraint"].items()})
        region,weight_scale=output_coords(integer)
        c=constraints_delta(constraint,head.weight.detach().numpy(),base,moves,region,weight_scale)
        slope=state_data["calibrator"].numpy()
        prediction+=c*slope[0]/max(slope[1],1e-16)
    return {"forwards":len(moves)+1,"rmae":float(np.abs(prediction-held).mean()/max(np.abs(held).mean(),1e-10)),
            **metrics(prediction,held)}


def evaluate(path,manifest,output=None):
    if path.name not in manifest["test_run_ids"]:
        raise ValueError("Blinded evaluation manifest does not permit this run")
    destination=path/"locked-test.json" if output is None else output/f"{path.name}-locked-test.json"
    if destination.exists():
        raise FileExistsError(destination)
    config=json.loads((path/"config.json").read_text())
    meta=json.loads((path/"metadata.json").read_text())
    stored=json.loads((path/"summary.json").read_text())
    assert meta["status"]=="completed" and not stored["test_evaluated"]
    learning,ref=config["learning"],config["reference"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    initial=legacy.old.Decoder(**ref["model"])
    scales,centers=lattice_for(initial,legacy.old.DiscreteWeights(initial,*learning["int4_bounds"]).scales,False)
    bounds=learning["int4_bounds"]
    cached={}
    pairs={}
    short={}
    results=[]
    for row in stored["results"]:
        task,seed,method=row["dataset"],row["seed"],row["method"]
        task_root=path/task/f"seed-{seed}"/method
        cp=task_root/"selected.pt"
        assert sha256(cp.read_bytes())==row["checkpoint_sha256"],task_root
        chosen=torch.load(cp,weights_only=True)
        torch.manual_seed(seed)
        model=legacy.old.Decoder(**ref["model"])
        if task not in cached:
            cached[task]=dataset_set(task,learning,ref)
        data,tags=cached[task]
        replay=legacy.assess_codes(method,model,chosen,scales,centers,bounds,data["validation"],learning["batch_size"])
        assert abs(replay["nll"]-row["selected"]["nll"])<1e-6 and replay["accuracy"]==row["selected"]["accuracy"]
        discrete=method not in ("fp32","qat")
        if discrete:
            _,integer,_=legacy.build_arm("rbf",model,scales,centers,learning,ref)
            current=legacy.MutableCodes(integer).current
        exact={}
        forwards=backwards=interventions=0
        reserved=set(row["reserved"])
        with gzip.open(task_root/"observations.jsonl.gz","rt") as log:
            for i,line in enumerate(log,1):
                item=json.loads(line)
                assert item["step"]==i and item["forwards"]==query_cost(method),task_root
                assert reserved.isdisjoint(item["batch"])
                forwards+=item["forwards"]
                backwards+=item["backwards"]
                interventions+=item.get("intervention_forwards",0)
                if discrete:
                    if item["accepted_axes"]:
                        winner=min(item["candidates"],key=lambda c:c["loss"] if "loss" in c else c["delta"])
                        axes=np.asarray(winner["axes"],dtype=np.intp)
                        assert item["accepted_axes"]==winner["axes"]
                        current[axes]=winner["codes"]
                    if forwards in (config["plan"]["confirm_forwards"],config["plan"]["extended_forwards"]):
                        exact[forwards]=current.copy()
        assert (forwards,backwards,interventions)==(row["forwards"],row["backwards"],row["intervention_forwards"])
        if discrete:
            state_data=torch.load(task_root/"end-state.pt",weights_only=True)
            saved=state_data["codes"]
            assert np.array_equal(current,np.concatenate([saved[name].numpy().ravel() for name in integer.names]).astype(np.int16)-bounds[0])
        test=legacy.assess_codes(method,model,chosen,scales,centers,bounds,data["test"],learning["batch_size"])
        evidence={"dataset":task,"seed":seed,"method":method,"selected_step":row["selected"]["step"],
                  "forwards":forwards,"backwards":backwards,"intervention_forwards":interventions,"trace_exact":discrete,
                  "validation_error":abs(replay["nll"]-row["selected"]["nll"]),"test":test,"same_forward_test":[]}
        if discrete:
            probe=probe_field(row,state_data,model,scales,centers,bounds,data["train"],config["settings"],config["plan"])
            if probe is not None:
                evidence["locked_field_probe"]=probe
        if tags is not None:
            if task not in pairs:
                pairs[task]=locked_pairs(task,data,tags)
                short[task]={n:ngram(data["train"].numpy(),data["test"].numpy(),tags["test"],n,
                                    ref["model"]["vocab"],tags["train"][:,:,0]>0) for n in (1,2,4)}
            if method=="fp32":
                model.load_state_dict(chosen)
                model.eval()
            else:
                IntegerState(model,chosen,scales,bounds,centers)
            evidence.update(context_for(task,model,data["test"],tags["test"],learning["batch_size"],pairs[task]))
        for budget,flat in exact.items():
            state={name:torch.from_numpy((part+bounds[0]).astype(np.int8)).reshape_as(integer.codes[name])
                   for name,part in zip(integer.names,np.split(flat,integer.ends[:-1]),strict=True)}
            expected=next(point for point in row["validation"] if point["forwards"]==budget)
            result=legacy.assess_codes(method,model,state,scales,centers,bounds,data["validation"],learning["batch_size"])
            assert abs(result["nll"]-expected["nll"])<1e-6,task_root
            equal=legacy.assess_codes(method,model,state,scales,centers,bounds,data["test"],learning["batch_size"])
            if tags is not None:
                IntegerState(model,state,scales,bounds,centers)
                equal["context"]=targeted(model,data["test"],tags["test"],learning["batch_size"])
            evidence["same_forward_test"].append({"training_forwards":budget,**equal})
        results.append(evidence)
    write_json(destination,{"results":results,"short_context":short})
    return {"run":path.name,"cases":len(results),"exact_discrete_traces":sum(row["trace_exact"] for row in results),
            "max_validation_error":max(row["validation_error"] for row in results)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locked-manifest",type=Path,required=True)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--audit-output-root",type=Path)
    args=parser.parse_args()
    manifest=json.loads(args.locked_manifest.read_text())
    output=None
    if args.audit_output_root is not None:
        now=datetime.now(timezone.utc)
        output=args.audit_output_root/"E531"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
        output.mkdir(parents=True)
    results=[evaluate(run,manifest,output) for run in args.runs]
    for audit in results:
        print(json.dumps(audit),flush=True)
    if output is not None:
        write_json(output/"audit.json",{"results":results,"manifest":manifest,"status":"completed"})
        print(output.resolve(),flush=True)
