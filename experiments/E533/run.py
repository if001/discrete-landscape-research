"""Isolated one-run benchmark with separate presentation and time budgets."""

import argparse
import copy
import json
import math
import os
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]

from experiments.E513.run import scoped_metrics
from experiments.E525.run import dataset_set
from landscape.panels import write_json
from lowbit_learning.interfaces import Adam, BPDirect, Search


def config():
    folder=ROOT/"configs"/"experiments"
    read=lambda label:json.loads((folder/f"{label}.json").read_text())
    prior=read("E525")
    settings=read("E505")|{key:prior[key] for key in ("pool_size","joint_width","state_budget","compact_ratio","scales")}
    return {"plan":read("E533"),"learning":read("E501"),"ref":read("E000"),"search":settings, "feedback":read("E536")}


def engine(method, cfg, seed, rate, custom=None):
    if method in ("R0","R1"):
        return Adam(cfg,seed,rate,method)
    if method in ("R2","R4"):
        return Search(cfg,seed,rate,method)
    if method in ("R3","D-round","D-SR","D-counter"):
        return BPDirect(cfg,seed,rate,method)
    return custom[method](cfg,seed,rate,method)


@torch.no_grad()
def evaluate(model, data, batch, tags=None):
    losses,correct=[],[]
    for tokens in data.split(batch):
        logits=model.logits(tokens[:,:-1])
        y=tokens[:,1:]
        value=F.cross_entropy(logits.transpose(1,2),y,reduction="none")
        losses.append(value.cpu().numpy())
        correct.append((logits.argmax(-1)==y).cpu().numpy())
    l,a=np.concatenate(losses),np.concatenate(correct)
    nll=float(l.mean())
    entry={"nll":nll,"ppl":math.exp(nll),"accuracy":float(a.mean()),"eval_forwards":len(losses)}
    if tags is not None:
        entry["context"]=scoped_metrics(l,a,tags[:,1:])
    return entry


def rss():
    with open("/proc/self/status") as f:
        return int(next(line.split()[1] for line in f if line.startswith("VmRSS:")))


def run(args, custom, settings=None, *, resume=None, validation_probe=None):
    cfg=config() if settings is None else settings
    torch.set_num_threads(cfg["plan"]["threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    sets,tags=dataset_set(args.task,cfg["learning"],cfg["ref"])
    batch=args.batch or cfg["learning"]["batch_size"]
    model=engine(args.method,cfg,args.seed,args.rate,custom)
    setup_rng=np.random.default_rng(args.seed+713)
    warm=torch.stack([sets["train"][i] for i in setup_rng.choice(len(sets["train"]),batch,replace=False)])
    base_rss=rss()
    before=copy.deepcopy(model.state_dict())
    model.step(warm)
    model.step(warm)
    model=engine(args.method,cfg,args.seed,args.rate,custom)
    model.load_state_dict(before)
    del before
    model_before_training_rss=rss()
    rng=np.random.default_rng(args.seed+52520)
    reserved=np.random.default_rng(args.seed+52588).choice(len(sets["train"]),batch,replace=False)
    train=np.setdiff1d(np.arange(len(sets["train"])),reserved)
    keys=("full_f","full_b","local_f","local_b","projected_paths","estimated_flops","queried_candidates",
          "changed","saturated","accepted_axes")
    counters=dict.fromkeys(keys,0)
    total=step=0
    spec=cfg["ref"]["model"]
    per_token=2*(spec["layers"]*(4*spec["width"]**2+2*spec["width"]*spec["ff_width"])+spec["width"]*spec["vocab"])
    per_token+=4*spec["layers"]*spec["width"]*spec["context"]
    full_flops=per_token*batch*spec["context"]
    step_metrics=[]
    if resume is not None:
        model.load_state_dict(resume["model"])
        rng.bit_generator.state = resume["data_rng"]
        step = resume["step"]

    def validate():
        result = evaluate(model, sets["validation"], batch, None if tags is None else tags["validation"])
        if validation_probe is not None:
            result.update(validation_probe(model))
        return result

    start_step = step
    initial = validate()
    if resume is not None and abs(initial["nll"] - resume["validation_nll"]) > resume["validation_atol"]:
        raise ValueError(f"Resume validation drift: {initial['nll']} versus {resume['validation_nll']}")
    timeline=[{"step":step,"seconds":0,**initial}]
    best_state=None
    snapshots=0.
    failure=None

    def record_best():
        nonlocal best_state
        point = timeline[-1]
        if getattr(args, "best_validation", False) and (best_state is None or point["nll"] < best_state["validation_nll"]):
            best_state = {"model": copy.deepcopy(model.state_dict()), "data_rng": copy.deepcopy(rng.bit_generator.state),
                          "step": point["step"], "validation_nll": point["nll"]}

    record_best()
    while step<args.steps or args.seconds is not None:
        if args.seconds is not None:
            begin=perf_counter()
            last=copy.deepcopy(model.state_dict())
            prior_rng=copy.deepcopy(rng.bit_generator.state)
            snapshots+=perf_counter()-begin
        chosen=rng.choice(train,batch,replace=False)
        start=perf_counter()
        row=model.step(sets["train"][chosen])
        elapsed=perf_counter()-start
        if args.seconds is not None and total+elapsed>args.seconds:
            model.load_state_dict(last)
            rng.bit_generator.state=prior_rng
            break
        invalid=[key for key in ("loss","block_losses","target_errors","inverse_errors")
                 if any(not math.isfinite(value) for value in np.atleast_1d(row.get(key, [])))]
        if invalid:
            failure={"attempted_step":step+1,"metrics":invalid}
            if args.seconds is not None:
                model.load_state_dict(last)
                rng.bit_generator.state=prior_rng
            break
        total+=elapsed
        row["estimated_flops"]=int(row.get("estimated_flops",0)+full_flops*(row.get("full_f",0)+2*row.get("full_b",0)))
        step+=1
        for key in keys:
            counters[key]+=row.get(key,0)
        step_metrics.append({"step":step,"seconds":total,"rows":chosen.tolist(),**row})
        if step%args.interval==0 or step==args.steps:
            timeline.append({"step":step,"seconds":total,**validate()})
            record_best()
    if failure is None and timeline[-1]["step"]!=step:
        timeline.append({"step":step,"seconds":total,**validate()})
        record_best()
    high=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory=model.memory()
    out=args.output_root/args.experiment/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    params=vars(args)|{"output_root":str(args.output_root)}
    write_json(out/"config.json",{"arguments":params,**cfg})
    write_json(out/"metadata.json",{"status":"completed" if failure is None else "nonfinite","device":"cpu","torch":str(torch.__version__),
        "platform":platform.platform(),"cpu_model":next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),None),"git":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "threads":torch.get_num_threads(),"cpu_count":os.cpu_count()})
    write_json(out/"summary.json",{"task":args.task,"method":args.method,"seed":args.seed,"lr":args.rate,
        "step":step,"start_step":start_step,"failure":failure,"training_seconds":total,"time_limit":args.seconds,"snapshot_seconds":snapshots,
        "presented_tokens":step*batch*cfg["ref"]["model"]["context"],
        "processed_full_forward_tokens":counters["full_f"]*batch*cfg["ref"]["model"]["context"],
        "budget":counters,"peak_rss_kib":high,"initial_rss_kib":base_rss,"before_training_rss_kib":model_before_training_rss,
        "memory":memory,"actual_bytes":sum(m["actual_bytes"] for m in memory.values()),
        "logical_bytes":math.ceil(sum(m["logical_bits"] for m in memory.values())/8),
        "curve":timeline})
    write_json(out/"observations.json",step_metrics)
    torch.save({"model":model.state_dict(),"data_rng":rng.bit_generator.state,
                "step":step},out/"checkpoint.pt")
    if best_state is not None:
        torch.save(best_state, out / "validation-best.pt")
    print(out.resolve(),flush=True)
    return out


def parser(experiment):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method",required=True)
    p.add_argument("--task",choices=("D1","D2","D3","D4"),required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--rate",type=float,required=True)
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--seconds",type=float)
    p.add_argument("--batch",type=int)
    p.add_argument("--interval",type=int,default=64)
    p.add_argument("--output-root",type=Path,default=ROOT/"runs")
    p.add_argument("--best-validation",action="store_true")
    p.set_defaults(experiment=experiment)
    return p


def main(experiment="E533",custom=None):
    run(parser(experiment).parse_args(),custom)


if __name__=="__main__":
    main()
