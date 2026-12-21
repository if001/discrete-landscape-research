"""Train on fixed or progressively refined, nested weight lattices."""

import argparse
import copy
import gzip
import itertools
import json
import os
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from experiments.E507.run import lattice
from experiments.E508.run import StudyCodes
from landscape.lattice import affine_levels, nested_factor, promote_surface
from landscape.learning import IntegerState, Quantized, datasets_for
from landscape.panels import sha256, write_json
from landscape.surface_models import AxisSurface


def expand(state, surface, levels, scales4, radius, probe, tolerance, discard):
    integer = state.integer
    before = float(legacy.old.token_loss(integer.model, probe))
    old_weights = {name: param.detach().clone() for name, param in integer.params.items()}
    multiplier = nested_factor(state.levels, levels)
    bounds, scales, centers = affine_levels(scales4, levels, radius)
    codes = {name: ((q.to(torch.int16)-integer.bounds[0])*multiplier+bounds[0]).to(torch.int8)
             for name, q in integer.codes.items()}
    model = IntegerState(integer.model, codes, scales, bounds, centers)
    after = float(legacy.old.token_loss(model.model, probe))
    maximum = max(float((model.params[n] - w).abs().max()) for n,w in old_weights.items())
    if maximum > tolerance or abs(after-before) > tolerance:
        raise RuntimeError(f"Expansion changed the weights or fixed probe loss: {maximum}, {after-before}")
    grown = promote_surface(surface, levels, radius, discard=discard)
    mutable = StudyCodes(model)
    if not discard:
        mutable.refresh(grown, range(len(mutable.current)))
    return mutable, grown, {"old_levels": state.levels, "new_levels": levels,
                            "max_abs_weight_difference": maximum, "probe_before": before,
                            "probe_after": after, "index_multiplier": multiplier, "history":len(grown.history)}


def constrained_step(state,surface,batch,rng,replay,settings,axes_count,mode):
    levels = state.levels
    origin = state.current
    allowed = np.arange(4)*nested_factor(4, levels)
    step = max(1,round((levels-1)/3))
    anchor=float(legacy.old.token_loss(state.integer.model,batch))
    rows=[]
    for i in range(4):
        axes=np.sort(rng.choice(len(origin),axes_count,replace=False))
        if mode=="common":
            choices=np.broadcast_to(allowed,(len(axes),len(allowed)))
        else:
            choices=np.clip(origin[axes,None]+np.array([-step,step]),0,levels-1)
        if i>=2:
            values=surface.rows(axes)
            losses=np.take_along_axis(values,choices,axis=1)
            losses=np.where(choices==origin[axes,None],np.inf,losses)
            codes=choices[np.arange(len(axes)),losses.argmin(axis=1)]
        else:
            codes=choices[np.arange(len(axes)),rng.integers(choices.shape[1],size=len(axes))]
        keep=codes!=origin[axes]
        axes,codes=axes[keep],codes[keep].astype(np.int16)
        y=state.evaluate(batch,(axes,codes)) if len(axes) else anchor
        if len(axes):
            surface.observe(origin,axes,codes,y-anchor)
        rows.append({"axes":axes.tolist(),"codes":codes.tolist(),"old_codes":origin[axes].tolist(),"loss":y})
    surface.replay(replay,settings["replay"])
    best=min(rows,key=lambda p:p["loss"])
    accepted=best["axes"] if best["loss"]<anchor else []
    if accepted:
        state.set(accepted,best["codes"],accepted=True)
    state.refresh(surface,updated=accepted)
    surface.changed_rows.clear()
    return {"loss":min(anchor,best["loss"]),"anchor":anchor,"accepted_axes":accepted,"candidates":rows,
            "forwards":1+sum(bool(row["axes"]) for row in rows),"backwards":0}


def run_case(plan,settings,ref,config,initial,scales4,data,kind,seed,method,args,directory):
    directory.mkdir(parents=True)
    schedule=plan["precisions"][method]
    radius=plan["radius"]
    values=copy.deepcopy(initial)
    if not args.own_initial:
        values=lattice(values,scales4,4,radius)[0].model
    integer,_=lattice(values,scales4,schedule[0],radius)
    state=StudyCodes(integer)
    qat=method.startswith("qat")
    if qat:
        model=Quantized(integer.model,integer.scales,integer.bounds,integer.centers)
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=ref["learning_rate"])
        surface=None
    else:
        model=integer.model
        optimizer=None
        surface=AxisSurface(len(state.current),settings["width"],settings["rate"],settings["damping"],
                            coordinates=np.linspace(-radius,radius,schedule[0]))
        surface.width_codes=settings["width"]
    promotes={args.steps//2+1:schedule[-1]} if len(schedule)==2 else (
        {args.steps//4+1:schedule[1],args.steps//2+1:schedule[-1]} if len(schedule)==3 else {}
    )
    batch_rng=torch.Generator().manual_seed(config["data_seed"]+100+seed)
    probe_rng=torch.Generator().manual_seed(config["data_seed"]+200+seed)
    rng=np.random.default_rng(seed+50301)
    replay=np.random.default_rng(seed+50501)
    batch_size=config["batch_size"]
    probe=data["train"][torch.randperm(len(data["train"]),generator=probe_rng)[:batch_size]]
    validation=[]
    switches=[]
    history_arrays={}
    seen=np.zeros(len(state.current),dtype=np.int32)
    moved=np.zeros(len(state.current),dtype=np.int32)
    movement=np.zeros(len(state.current),dtype=np.float64)
    origin_real=np.linspace(-radius,radius,schedule[0])[state.current]
    selected=best_codes=None
    forward=backward=probe_forwards=0
    elapsed=0.

    def assess(step):
        nonlocal selected,best_codes
        model_for_scores=model
        positions=state.current
        if qat:
            codes=model.codes()
            model_for_scores=IntegerState(copy.deepcopy(initial),codes,integer.scales,integer.bounds,
                                         integer.centers).model
            positions=np.concatenate([codes[name].numpy().ravel() for name in integer.names]).astype(np.int16)
            positions-=integer.bounds[0]
        score=legacy.old.metrics(model_for_scores,data["validation"],batch_size)
        validation_forwards=score.pop("forwards")
        real=np.linspace(-radius,radius,state.levels)[positions]
        entry={"step":step,"levels":state.levels,"forwards":forward,"backwards":backward,
               "elapsed":elapsed,"seen":int((seen>0).sum()),"unique_changed":int((moved>0).sum()),
               "changes":int(moved.sum()),"absolute_displacement_int4_units":float(np.mean(np.abs(real-origin_real))),
               "cumulative_movement_int4_units":float(movement.mean()),
               "endpoint_fraction":float(((positions==0)|(positions==state.levels-1)).mean()),
               "surface_bytes":surface.bytes() if surface is not None else None,
               "validation_forwards":validation_forwards,"forward_tokens":forward*batch_size*ref["model"]["context"],
               **score}
        validation.append(entry)
        if state.levels==schedule[-1] and (selected is None or entry["nll"]<selected["nll"]):
            selected=entry
            best_codes=legacy.old.snapshot("qat" if qat else "discrete",model,integer)
        if not qat and (step==0 or step in plan["checkpoint_steps"] or step==args.steps):
            history_arrays.update({f"{step}_visits":seen.copy(),f"{step}_changes":moved.copy(),
                                   f"{step}_positions":state.current.copy(),f"{step}_movement":movement.copy()})

    assess(0)
    with gzip.open(directory/"observations.jsonl.gz","xt",compresslevel=3) as trace:
        for s in range(1,args.steps+1):
            start=perf_counter()
            if s in promotes:
                state,surface,event=expand(state,surface,promotes[s],scales4,radius,probe,
                                           plan["comparison_tolerance"],method.endswith("reset"))
                switches.append({"step":s,"seconds":perf_counter()-start,**event})
                probe_forwards+=2
                integer,model=state.integer,state.integer.model
            batch=data["train"][torch.randint(len(data["train"]),(batch_size,),generator=batch_rng)]
            if qat:
                row=legacy.old.train_step("qat",model,integer,optimizer,batch,rng,rng,config)
            elif args.proposals=="all":
                row=legacy.landscape_step(state,surface,plan["proposal_axes"],batch,rng,replay,settings,True,False)
            else:
                row=constrained_step(state,surface,batch,rng,replay,settings,plan["proposal_axes"],args.proposals)
            elapsed+=perf_counter()-start
            forward+=row["forwards"]
            backward+=row["backwards"]
            if not qat:
                for proposal in row["candidates"]:
                    seen[proposal["axes"]]+=1
                if row["accepted_axes"]:
                    best=min(row["candidates"],key=lambda p:p["loss"])
                    changed=best["axes"]
                    moved[changed]+=1
                    movement[changed]+= np.abs(np.asarray(best["codes"])-best["old_codes"])*(2*radius/(state.levels-1))
            trace.write(json.dumps({"step":s,"levels":state.levels,**row},allow_nan=False)+"\n")
            if s==args.steps or s in plan["checkpoint_steps"] or forward in plan["forward_targets"]:
                assess(s)

    checkpoint=directory/"selected.pt"
    torch.save(best_codes,checkpoint)
    model= IntegerState(copy.deepcopy(initial),best_codes,integer.scales,integer.bounds,integer.centers).model
    test=legacy.old.metrics(model,data["test"],batch_size)
    if not qat:
        np.savez_compressed(directory/"activity.npz",**history_arrays)
        torch.save({"surface":{k:torch.from_numpy(v) for k,v in surface.state_dict().items()},
                    "state":integer.codes,"rng":rng.bit_generator.state,"replay":replay.bit_generator.state,
                    "batch_rng":batch_rng.get_state()},directory/"end-state.pt")
    return {"dataset":kind,"seed":seed,"method":method,"schedule":schedule,"switches":switches,
            "validation":validation,"selected":selected,"test":test,"forwards":forward,"backwards":backward,
            "probe_forwards":probe_forwards,"checkpoint_sha256":sha256(checkpoint.read_bytes()),
            "lattice":{"bounds":integer.bounds,"scales":integer.scales,"centers":integer.centers}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    parser.add_argument("--steps",type=int,default=2048)
    parser.add_argument("--methods",nargs="+")
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--own-initial",action="store_true")
    parser.add_argument("--proposals",choices=("all","common","distance"),default="all")
    args=parser.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E512.json").read_text())
    settings=json.loads((ROOT/plan["e505_config"]).read_text())
    config=json.loads((ROOT/plan["e501_config"]).read_text())
    ref=json.loads((ROOT/config["reference_config"]).read_text())
    methods=args.methods or plan["main_methods"]
    if args.smoke:
        args.steps=6
        methods=["int4","2-4","2-4-8","2-8","2-4-reset","qat2","qat8"]
        config.update(seeds=[0],datasets=["D1"])
    elif args.seeds:
        config["seeds"]=args.seeds
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*config["int4_bounds"]).scales
    datasets={kind:datasets_for(kind,config,ref) for kind in config["datasets"]}
    now=datetime.now(timezone.utc)
    directory=args.output_root/"E512"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    write_json(directory/"config.json",{"plan":plan,"base":config,"reference":ref,"settings":settings,
                                        "methods":methods,"steps":args.steps,"own_initial":args.own_initial,
                                        "proposals":args.proposals})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "started_at":now.isoformat(),"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),
          "device":"cpu","affinity":sorted(os.sched_getaffinity(0))}
    write_json(directory/"metadata.json",meta)
    started=perf_counter()
    try:
        rows=[]
        for seed in config["seeds"]:
            torch.manual_seed(seed)
            initial=legacy.old.Decoder(**ref["model"])
            torch.save({n:p.detach().clone() for n,p in initial.named_parameters() if n not in scales},
                       directory/f"seed-{seed}-fixed.pt")
            for kind,method in itertools.product(datasets,methods):
                case=directory/kind/f"seed-{seed}"/method
                row=run_case(plan,settings,ref,config,initial,scales,datasets[kind],kind,seed,method,args,case)
                write_json(case/"result.json",row)
                rows.append(row)
                print(f"Completed {kind} seed {seed} {method}",flush=True)
        write_json(directory/"summary.json",{"results":rows,"elapsed_seconds":perf_counter()-started,
                                             "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        meta["status"]="completed"
    except BaseException as exc:
        meta.update(status="failed",error=repr(exc))
        raise
    finally:
        meta["ended_at"]=datetime.now(timezone.utc).isoformat()
        write_json(directory/"metadata.json",meta)
    print(directory.resolve())


if __name__=="__main__":
    main()
