"""Measure and use repeated-batch agreement without retaining sample histories."""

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
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.E505 import run as legacy
from experiments.E514.run import write_json
from experiments.E520.checkpoints import archive_digest
from experiments.E525.run import dataset_set, lattice_for
from experiments.E526.replay import source_states
from experiments.E526.run import files, geometry, make_field, observe, records
from landscape.energy_proposals import choose
from landscape.matched_moves import matched_pool
from landscape.uncertainty import BatchNoise


def group_weights(base, move, scales, labels, count):
    a, q, _ = move
    return BatchNoise.components(labels[a], (q.astype(float)-base[a])*scales[a], count)


def learn(method, field, stats, base, move, weights, deltas, initial_std, rng):
    a, q, _ = move
    target = float(np.mean(deltas))
    if method.startswith("C3"):
        variance = float(np.var(deltas, ddof=1))
        agreement = abs(np.mean(np.sign(deltas)))
        reliability = (.25+.75*agreement)/(1+variance/(initial_std**2))
        before = field.predict_delta(base,a,q)
        target = before + reliability*(target-before)
    elif method.startswith("C4"):
        target = float(np.mean(deltas*rng.choice([-1,1],size=len(deltas))))
    field.update(base,a,q,target)
    stats.observe(weights,deltas)


def predictions(method, field, stats, base, moves, weights, multiplier):
    raw = np.array([field.predict_delta(base,a,q) for a,q,_ in moves])
    deviation = np.sqrt([stats.predict(w) for w in weights])
    adjusted = raw + multiplier*deviation if method.startswith(("C2","C4")) else raw
    return raw, deviation, adjusted


def unpack(row):
    return np.asarray(row["axes"],dtype=np.intp),np.asarray(row["codes"],dtype=np.int8),row["l2"]


def fixed_panel(panel, state, base, train, plan, learning, settings, out):
    task, seed, step = (panel[k] for k in ("dataset","seed","step"))
    state.set(np.arange(len(base)),base,accepted=True)
    scales, names, labels = geometry(state.integer)
    fit=panel["fits"]
    held=panel["candidates"][:32]
    fit_moves=[unpack(row) for row in fit]
    moves=[unpack(row) for row in held]
    weights=[group_weights(base,m,scales,labels,len(names)) for m in moves]
    fit_weights=[group_weights(base,m,scales,labels,len(names)) for m in fit_moves]
    excluded=np.unique([i for key in ("fit_batch","source_batch","transfer_batch") for i in panel[key]])
    rng=np.random.default_rng([seed,527,step])
    rows=rng.choice(np.setdiff1d(np.arange(len(train)),excluded),(2,3,learning["batch_size"]),replace=False)
    fits=np.column_stack([[r["delta"] for r in fit],*(observe(state,train[b],fit_moves) for b in rows[0])])
    source=np.column_stack([[r["delta"] for r in held],*(observe(state,train[b],moves) for b in rows[1])])
    target=np.array([r["transfer_delta"] for r in held])
    aggregate=[]
    for method,(batches,_) in plan["methods"].items():
        field=make_field("compact-joint",state.integer,settings,seed)
        stats=BatchNoise(len(names),plan["initial_batch_noise_std"])
        random=np.random.default_rng([seed,52704,step])
        for move,w,deltas in zip(fit_moves,fit_weights,fits[:,:batches],strict=True):
            learn(method,field,stats,base,move,w,deltas,plan["initial_batch_noise_std"],random)
        prediction,sigma,score=predictions(method,field,stats,base,moves,weights,plan["uncertainty_multiplier"])
        error=target-prediction
        for count in (4,8):
            selected=choose(score,count,plan["selection"],np.random.default_rng([seed,52707,step,count]))
            wanted=source[:,:batches].mean(axis=1)
            winner=selected[np.argmin(wanted[selected])]
            aggregate.append({"method":method,"same_candidate_count":count,"source_forward_count":batches*(count+1),
                              "selection":selected.tolist(),"winner":int(winner),"transfer_delta":float(target[winner]),
                              "transfer_regret":float(target[winner]-target.min()),
                              "transfer_improved":bool(target[winner]<0),"source_improved":int(np.sum(wanted<0)),
                              "sign_agreement":float(np.mean(np.abs(np.sign(source[:,:batches]).mean(axis=1)))),
                              "predicted_sigma_mean":float(sigma.mean()),
                              "absolute_error_mean":float(np.abs(error).mean()),
                              "within_one_sigma":float(np.mean(np.abs(error)<=sigma)),
                              "aux_bytes":sum(a.nbytes for a in stats.state_dict().values())})
    np.savez_compressed(out/f"{task}-{seed}-{step}.npz", fit=fits, source=source, transfer=target, extra_batch_indices=rows)
    return {"dataset":task,"seed":seed,"step":step,"direction":panel["direction"],"l0":panel["l0_target"],
            "source_panel":f"{task}-{seed}-{step}-{panel['l0_target']}-{panel['direction']}.json",
            "new_diagnostic_forwards":3*(len(fits)+1)+3*(len(source)+1),"results":aggregate}


def fixed(args, plan, base_plan, learning, ref, settings, out, tasks, seeds):
    if archive_digest(args.panels) != args.panels_sha256:
        raise ValueError("E526 panel archive does not match its recorded SHA-256")
    with ZipFile(args.panels) as source:
        paths=set(source.namelist())
        results=[]
        for task,seed in itertools.product(tasks,seeds):
            key="d12" if task in ("D1","D2") else "d34"
            filename,digest=base_plan["source_archives"][key]
            old=args.drive_root/"runs"/"E525"/filename
            if archive_digest(old) != digest:
                raise ValueError("E525 source archive changed")
            with ZipFile(old) as archive:
                state,snapshots,_,_,_=source_states(archive,task,seed,base_plan["source_method"],base_plan["checkpoint_steps"])
            train=dataset_set(task,learning,ref)[0]["train"]
            for step,base in snapshots.items():
                suffix=f"/{task}-{seed}-{step}-{args.size}-{args.direction}.json"
                member, = [name for name in paths if name.endswith(suffix)]
                panel=json.loads(source.read(member))
                results.append(fixed_panel(panel,state,base,train,plan,learning,settings,out))
            write_json(out/"summary.json",results)
            print(f"Completed {task} {seed} fixed",flush=True)


def closed(args, task, seed, method, plan, base_plan, learning, ref, settings, out):
    batch_count, query_count=plan["methods"][method]
    budget=plan["pilot_budget"] if args.mode=="pilot" else plan["forward_budget"]
    steps=4 if args.mode=="smoke" else budget//(batch_count*(1+query_count))
    if args.mode!="smoke" and steps*batch_count*(1+query_count)!=budget:
        raise ValueError("Inexact Forward budget")
    datasets,_=dataset_set(task,learning,ref)
    train=datasets["train"]
    torch.manual_seed(0)
    base_model=legacy.old.Decoder(**ref["model"])
    lattice=legacy.old.DiscreteWeights(base_model,*learning["int4_bounds"]).scales
    lattice,centers=lattice_for(base_model,lattice,False)
    torch.manual_seed(seed)
    initial=legacy.old.Decoder(**ref["model"])
    model,integer,_=legacy.build_arm("rbf",initial,lattice,centers,learning,ref)
    state=legacy.MutableCodes(integer)
    scale,names,labels=geometry(integer)
    field=make_field("compact-joint",integer,settings,seed)
    stats=BatchNoise(len(names),plan["initial_batch_noise_std"])
    batch_rng=np.random.default_rng([seed,52701])
    proposal_rng=np.random.default_rng([seed,52702])
    select_rng=np.random.default_rng([seed,52703])
    shuffle_rng=np.random.default_rng([seed,52704])
    batch_size=learning["batch_size"]
    reserved=np.random.default_rng([seed,52705]).choice(len(train),batch_size,replace=False)
    train_idxs=np.setdiff1d(np.arange(len(train)),reserved)
    checks=[]
    forwards,diagnostic_forwards,query_total=0,0,0
    elapsed=0.
    out.mkdir(parents=True)
    with gzip.open(out/"observations.jsonl.gz","wt",compresslevel=3) as trace:
        for i in range(steps):
            tick=perf_counter()
            base=state.current.copy()
            pool,_=matched_pool(base,scale,args.size,base_plan["displacements"][str(args.size)],
                                plan["pool_size"],args.direction,proposal_rng)
            weights=[group_weights(base,m,scale,labels,len(names)) for m in pool]
            pred,sigma,score=predictions(method,field,stats,base,pool,weights,plan["uncertainty_multiplier"])
            chosen=choose(score,query_count,plan["selection"],select_rng)
            batch_ids=batch_rng.choice(train_idxs,(batch_count,batch_size),replace=False)
            moves=[pool[k] for k in chosen]
            observations=np.stack([observe(state,train[ids],moves) for ids in batch_ids],axis=1)
            forward=batch_count*(len(moves)+1)
            forwards+=forward
            query_total+=query_count
            for index,move,deltas in zip(chosen,moves,observations,strict=True):
                learn(method,field,stats,base,move,weights[index],deltas,plan["initial_batch_noise_std"],shuffle_rng)
            average=observations.mean(axis=1)
            winner=int(np.argmin(average))
            axes,codes,_=moves[winner]
            accepted=bool(average[winner]<0)
            elapsed+=perf_counter()-tick
            if ((i+1)*forward) % (plan["transfer_diagnostic_forward_interval"] if args.mode!="smoke" else forward)==0:
                transfer=observe(state,train[reserved],pool)
                diagnostic_forwards+=len(pool)+1
                winner_in_pool=chosen[winner]
                checks.append({"step":i+1,"forward":forwards,"best_selected_delta":float(transfer[winner_in_pool]),
                               "accepted":accepted,"transfer_improved":bool(transfer[winner_in_pool]<0),
                               "transfer_regret":float(transfer[winner_in_pool]-min(transfer)),
                               "mean_predicted_std":float(sigma[chosen].mean())})
            if accepted:
                state.set(axes,codes,accepted=True)
            trace.write(json.dumps({"step":i+1,"train_indices":batch_ids.tolist(),"forwards":forward,
                                   "observations":observations.tolist(),"chosen":chosen.tolist(),
                                   "candidates":records(base,moves,labels,prediction=pred[chosen],delta=average),
                                   "accepted_axes":axes.tolist() if accepted else []})+"\n")
    torch.save({"codes":integer.codes,"field":{k:torch.from_numpy(v) for k,v in field.state_dict().items()},
                "stats":{k:torch.from_numpy(v) for k,v in stats.state_dict().items()},
                "rng":{name:rng.bit_generator.state for name,rng in (("batch",batch_rng),("proposal",proposal_rng),
                       ("selection",select_rng),("shuffle",shuffle_rng))}},out/"end-state.pt")
    return {"dataset":task,"seed":seed,"method":method,"direction":args.direction,"l0":args.size,
            "forwards":forwards,"nll_tokens":forwards*batch_size*(train.shape[1]-1),"candidate_queries":query_total,"steps":steps,
            "diagnostic_forwards":diagnostic_forwards,"reserved":reserved.tolist(),"diagnostics":checks,
            "validation":legacy.old.metrics(model,datasets["validation"],batch_size),"elapsed":elapsed,
            "aux_bytes":sum(a.nbytes for a in stats.state_dict().values())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","fixed","pilot","confirm"))
    parser.add_argument("--tasks",nargs="+")
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--methods",nargs="+")
    parser.add_argument("--direction",choices=("iid","disjoint"),default="iid")
    parser.add_argument("--size",type=int,choices=(128,256),default=256)
    parser.add_argument("--panels",type=Path)
    parser.add_argument("--panels-sha256")
    parser.add_argument("--drive-root",type=Path)
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    base_plan,learning,ref,settings=files()
    plan=json.loads((ROOT/"configs/experiments/E527.json").read_text())
    tasks=args.tasks or (["D1"] if args.mode=="smoke" else plan["datasets"])
    seeds=args.seeds or ([plan["pilot_seed"]] if args.mode in ("smoke","pilot") else plan["seeds"])
    methods=args.methods or (["C0","C3-2"] if args.mode=="smoke" else list(plan["methods"]))
    torch.set_num_threads(ref["cpu_threads"])
    out=args.output_root/"E527"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                                 "plan":plan,"learning":learning,"reference":ref,"E526":base_plan})
    metadata={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              "device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()}
    write_json(out/"metadata.json",metadata)
    try:
        if args.mode=="fixed":
            fixed(args,plan,base_plan,learning,ref,settings,out,tasks,seeds)
        else:
            results=[]
            for task,seed,method in itertools.product(tasks,seeds,methods):
                results.append(closed(args,task,seed,method,plan,base_plan,learning,ref,settings,
                                      out/f"{task}-seed-{seed}"/method))
                write_json(out/"summary.json",results)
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
