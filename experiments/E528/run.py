"""Evaluate exact linear constraints and signed Forward-only Transformer signals."""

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

from experiments.E514.run import metrics, write_json
from experiments.E520.checkpoints import archive_digest
from experiments.E525.run import dataset_set
from experiments.E526.replay import source_states
from experiments.E526.run import files, make_field, observe, scores, update
from experiments.E528.linear import linear_case
from landscape.constraint_field import QuadraticConstraint
from landscape.directional_signal import direct_projection, linear_capture, signed_codes, signed_intervention


def cases(module_name, state, base, train, selection, transfer, plan, seed, fitting, settings):
    integer=state.integer
    fitted=integer.model.get_submodule(module_name)
    name=module_name+".weight"
    slot=integer.names.index(name)
    start=0 if slot==0 else integer.ends[slot-1]
    stop=integer.ends[slot]
    baseline=base[start:stop]
    weight=fitted.weight.detach().cpu().numpy().copy()
    multiplier=integer.scales[name]
    batch=train[selection]
    live=linear_capture(integer.model,batch,fitted)
    direction,projection=direct_projection(live,batch[:,1:],plan["amplitude"],np.random.default_rng([seed,5282,slot]))
    x=live.inputs.reshape(-1,weight.shape[1]).cpu().numpy()
    current=live.outputs.reshape(-1,weight.shape[0]).cpu().numpy()
    residual=direction.reshape(current.shape)
    relation=residual.T@x/len(x)
    local=QuadraticConstraint(weight.shape[1],weight.shape[0])
    offset=fitted.bias.detach().cpu().numpy() if fitted.bias is not None else 0.
    local.observe(x,current+residual-offset)
    solved=local.direction(weight,damping=1.)
    signal_abs=np.outer(np.mean(np.abs(current),axis=0),np.mean(np.abs(x),axis=0))
    variations={"S0":(relation,"random",0),"S1-magnitude":(signal_abs,"magnitude",1),
                "S3":(relation,"direction",1),"S4-U3":(solved,"direction",1),
                "S5-shuffle":(solved,"shuffled",1)}
    derivative={}
    for length in plan["transformer_directions"]:
        target,slopes,count=signed_intervention(integer.model,batch,fitted,live,length,plan["amplitude"],
                                              np.random.default_rng([seed,5281,length,slot]))
        slope_direction=(target.reshape(current.shape).T@x)/len(x)
        variations[f"S2-{length}"]=(slope_direction,"direction",count+1)
        derivative[str(length)]=slopes.tolist()
    direction_results=[]
    for method,(gradient,mode,cost) in variations.items():
        proposals=[]
        for i in range(plan["proposals"]):
            rng=np.random.default_rng([seed,slot,5283,i])
            scores_in_direction=gradient if mode=="random" else gradient*np.exp(.75*rng.normal(size=gradient.shape))
            axes,codes=signed_codes(baseline,scores_in_direction,plan["changed_axes"],2,rng,mode=mode)
            proposals.append((axes+start,codes,2*multiplier*np.sqrt(len(axes))))
        source=observe(state,batch,proposals)
        held=observe(state,train[transfer],proposals)
        selected=int(np.argmin(source))
        comparison=[]
        for i,(axes,codes,_) in enumerate(proposals):
            new=weight.copy()
            new.reshape(-1)[axes-start]+=(codes.astype(float)-base[axes])*multiplier
            comparison.append({"axes":axes.tolist(),"codes":codes.tolist(),"source":float(source[i]),"transfer":float(held[i]),
                               "constraint_delta":float((local.energy(new)-local.energy(weight))[0])})
        equal_query_count=max(0,plan["proposals"]-cost)
        best_equal=int(np.argmin(source[:equal_query_count])) if equal_query_count else None
        direction_results.append({"method":method,"same_count_best":float(source[selected]),
                                  "same_count_transfer":float(held[selected]),"paying_for_signal_candidates":equal_query_count,
                                  "paying_for_signal_best":float(source[best_equal]) if best_equal is not None else None,
                                  "paying_for_signal_transfer":float(held[best_equal]) if best_equal is not None else None,
                                  "fraction_improved":float(np.mean(source<0)),"fraction_transfer":float(np.mean(held<0)),
                                  "signal_forwards":cost,"comparison_ceiling":plan["proposals"]+1,"moves":comparison})
    # Exogenous candidates compare what the field is formed from, without changing candidate supply.
    rng=np.random.default_rng([seed,5285,slot])
    def random_moves(count):
        moves=[]
        for _ in range(count):
            axes,codes=signed_codes(baseline,relation,plan["changed_axes"],2,rng,mode="random")
            moves.append((axes+start,codes,2*multiplier*np.sqrt(len(axes))))
        return moves
    fit=random_moves(32)
    held=random_moves(32)
    fit_delta=observe(state,train[fitting],fit)
    held_delta=observe(state,batch,held)
    true_transfer=observe(state,train[transfer],held)
    proxy=make_field("compact-joint",integer,settings,seed)
    for (a,q,_), value in zip(fit,fit_delta,strict=True):
        update(proxy,base,a,q,value)
    def constraints_for(moves):
        params=[]
        for axes,codes,_ in moves:
            new=weight.copy()
            new.reshape(-1)[axes-start]+=(codes.astype(float)-base[axes])*multiplier
            params.append(new)
        return local.energy(np.stack(params))-local.energy(weight)[0]
    cfit=constraints_for(fit)
    factor=float((cfit@fit_delta)/max(cfit@cfit,1e-12))
    cscore=constraints_for(held)
    ushapes={"zero":np.zeros(len(held)),"U0":scores(proxy,base,held),"U3":cscore}
    ushapes["U4"]=ushapes["U0"]+factor*cscore
    fields=[]
    for method, estimate in ushapes.items():
        pick=int(np.argmin(estimate))
        fields.append({"path":method,"rmae":float(np.mean(np.abs(estimate-held_delta))/max(np.abs(held_delta).mean(),1e-12)),
                       "transfer_delta":float(true_transfer[pick]), "transfer_regret":float(true_transfer[pick]-min(true_transfer)),
                       **metrics(estimate,held_delta)})
    return {"projection":module_name,"direction_results":direction_results,"field_results":fields,
            "local_state_bytes":local.state_bytes(),"random_feedback_bytes":projection.nbytes,
            "learned_local_parameters":local.gram.size+local.cross.size+1,
            "constraint_calibration":factor,"intervention_slopes":derivative,
            "physical_diagnostic_forwards":1+sum(2*n for n in plan["transformer_directions"])+
                 2*len(variations)*(plan["proposals"]+1)+3*(len(held)+1)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("linear","transformer","smoke"))
    parser.add_argument("--tasks",nargs="+")
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--drive-root",type=Path)
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E528.json").read_text())
    e526, learning, ref, settings=files()
    torch.set_num_threads(ref["cpu_threads"])
    now=datetime.now(timezone.utc)
    out=args.output_root/"E528"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":plan,"reference":ref,"learning":learning,
                                 "arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}})
    metadata={"status":"running","device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),
              "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip()}
    write_json(out/"metadata.json",metadata)
    try:
        rows=[]
        if args.mode in ("linear","smoke"):
            dims=plan["dimensions"] if args.mode=="linear" else [2,4]
            seeds=args.seeds or (plan["seeds"] if args.mode=="linear" else [plan["pilot_seed"]])
            for dim, seed, scenario in itertools.product(dims,seeds,plan["scenarios"]):
                row=linear_case(seed,dim,scenario,plan)
                with (out/f"linear-{dim}-{seed}-{scenario}.npz").open("xb") as handle:
                    np.savez_compressed(handle,**{name:row.pop(name) for name in ("x","y","points","truth")})
                rows.append(row)
            print(f"Completed {len(rows)} linear conditions",flush=True)
        if args.mode in ("transformer","smoke"):
            tasks=args.tasks or (["D1"] if args.mode=="smoke" else ["D1","D2","D3","D4"])
            selected_seeds=args.seeds or ([0] if args.mode=="smoke" else plan["seeds"])
            runtime=plan if args.mode!="smoke" else plan|{"proposals":4,"transformer_directions":[2]}
            for group,(filename,digest) in e526["source_archives"].items():
                selected=[task for task in tasks if (task in ("D1","D2"))==(group=="d12")]
                if not selected:
                    continue
                path=args.drive_root/"runs"/"E525"/filename
                if archive_digest(path)!=digest:
                    raise ValueError(f"E525 source digest differs: {path}")
                with ZipFile(path) as archive:
                    for task,seed in itertools.product(selected,selected_seeds):
                        state,snapshots,held,_,provenance=source_states(archive,task,seed,e526["source_method"],e526["checkpoint_steps"])
                        train=dataset_set(task,learning,ref)[0]["train"]
                        for step in ([512] if args.mode=="smoke" else [0,128,512]):
                            base=snapshots[step]
                            state.set(np.arange(len(base)),base,accepted=True)
                            rng=np.random.default_rng([seed,5287,step])
                            source,fit=rng.choice(np.setdiff1d(np.arange(len(train)),held),
                                                  (2,learning["batch_size"]),replace=False)
                            for name in (["output"] if args.mode=="smoke" else plan["modules"]):
                                row=cases(name,state,base,train,source,held,runtime,seed,fit,settings)
                                rows.append({"dataset":task,"seed":seed,"step":step,"source_batch":source.tolist(),
                                             "fit_batch":fit.tolist(),"transfer_batch":held,"provenance":provenance,**row})
                            write_json(out/"summary.json",rows)
                        print(f"Completed {task} {seed} transformer",flush=True)
        write_json(out/"summary.json",rows)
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
