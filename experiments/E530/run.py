"""Measure deformation profiles and replay retained fields on common trajectories."""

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

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E505 import run as legacy
from experiments.E514.run import difference, metrics
from experiments.E515.run import move
from experiments.E520.checkpoints import archive_digest
from experiments.E529.artificial import make_truth
from landscape.basis_field import BasisField
from landscape.compact_field import CompactField, _hash
from landscape.joint_surface import JointSurface,Observation
from landscape.mixture_field import MixtureField
from landscape.panels import write_json
from landscape.range_field import RangeField


def load_panel(archive, key):
    suffix=f"/{key}-observations.json"
    matches=[name for name in archive.namelist() if name.endswith(suffix)]
    for member in matches:
        payload=json.loads(archive.read(member))
        if len(payload["observed"])>=2048:
            break
    else:
        raise ValueError(f"Missing 2,048-observation source: {key}")
    bases=[np.array(row,dtype=np.int8) for row in payload["bases"]]
    def parse(row):
        i,a,q,d=row
        return Observation(bases[i],np.asarray(a,dtype=np.intp),np.array(q,dtype=np.int8),d)
    return [parse(x) for x in payload["observed"]],{int(k):[parse(x) for x in rows] for k,rows in payload["probes"].items()},member


def synthetic_panel(seed,moving,budgets):
    rng=np.random.default_rng([seed,53001])
    n=4
    truth,_,_=make_truth(n,"wide_local",rng)
    anchors=rng.integers(0,16,(len(budgets),n),dtype=np.int8)
    if not moving:
        anchors[:]=anchors[0]
    groups={}
    reserved=set()
    for i,budget in enumerate(budgets):
        base=anchors[i]
        rows=[]
        while len(rows)<32:
            candidate=rng.integers(0,16,n,dtype=np.int8)
            key=base.tobytes(),candidate.tobytes()
            if not np.array_equal(candidate,base) and key not in reserved:
                reserved.add(key)
                rows.append(difference(base,candidate,truth(candidate)-truth(base)))
        groups[budget]=rows
    samples=[]
    for i in range(budgets[-1]):
        base=anchors[np.searchsorted(budgets[1:],i,side="right")]
        while True:
            cand=rng.integers(0,16,n,dtype=np.int8)
            if (base.tobytes(),cand.tobytes()) not in reserved and not np.array_equal(cand,base):
                samples.append(difference(base,cand,truth(cand)-truth(base)))
                break
    return samples,groups


def projections(dim,seed,rank):
    rng=np.random.default_rng([seed,53002,dim])
    return rng.choice([-1.,1.],size=(min(dim,rank),dim)).astype(np.float32)/np.sqrt(dim)


def observe(field,row,kind,i,total):
    if isinstance(field,JointSurface):
        field.update(row)
    elif isinstance(field,RangeField):
        if kind=="range-reset":
            field.reset()
        if kind=="range-staged":
            band=0 if i<total/4 else 1 if i<total/2 else 2
            field.update(row.base,row.axes,row.codes,row.delta,band=band)
        else:
            field.update(row.base,row.axes,row.codes,row.delta)
    elif isinstance(field,MixtureField):
        field.update(row.base,row.axes,row.codes,row.delta,move_shape=True)
    else:
        field.update(row.base,row.axes,row.codes,row.delta)


def forecast(field,rows):
    return np.asarray([field.predict_delta(row.base,row.axes,row.codes) for row in rows])


def measure(field,rows):
    predicted=forecast(field,rows)
    truth=np.asarray([row.delta for row in rows])
    error=metrics(predicted,truth)
    denom=np.abs(truth).mean()
    error["rmae"]=error["mae"]/float(denom) if denom>1e-10 else None
    return error


def make_factory(rows,seed,config):
    n=len(rows[0].base)
    projection=projections(n,seed,config["projection_rank"]) if n>4 else np.eye(n,dtype=np.float32)
    rng=np.random.default_rng([seed,53003])
    center=projection@(rows[0].base.astype(float)/7.5-1.)
    centers=center+rng.uniform(-1.2,1.2,(config["center_count"],len(center)))
    widths=config["widths"]
    temperature=float(np.std([r.delta for r in rows[:32]]))+.00001
    def factory(kind):
        if kind=="phase8-hash":
            return CompactField(np.zeros(n,dtype=int),max(64,n//10),seed=seed,joint=False,bandwidths=[widths[1]]*3)
        if kind=="basis":
            return BasisField(projection)
        if kind=="mixture":
            return MixtureField(projection,4,np.random.default_rng([seed,53004]),heterogenous=True,temperature=temperature)
        if kind=="center-phase7":
            return JointSurface(n,joint_width=.45,center_limit=512,max_bytes=8*2**20)
        if kind=="center-same-cap":
            cap=RangeField(projection,centers,[widths[1]]*3).state_bytes()
            empty=JointSurface(n,additive="none",joint_width=.45)
            minimum=empty.bytes()+n+2*(n+16)
            return JointSurface(n,additive="none",joint_width=.45,center_limit=2048,max_bytes=max(cap,minimum))
        if kind=="range-compact":
            return RangeField(projection,centers,[widths[1]]*3,compact=True)
        if kind in ("range-mixed","range-staged"):
            return RangeField(projection,centers,widths)
        return RangeField(projection,centers,[widths[1]]*3)
    return factory


def capacity(field):
    return field.bytes() if isinstance(field,JointSurface) else field.state_bytes()


def run_retention(rows,probes,seed,config,out,label,allow_staged):
    factory=make_factory(rows,seed,config)
    methods=["phase8-hash","range-fixed","range-compact","range-reset","range-mixed","basis","mixture",
             "center-phase7","center-same-cap"]
    if allow_staged:
        methods.append("range-staged")
    results=[]
    for kind in methods:
        field=factory(kind)
        beginning=capacity(field)
        history=[]
        for i in range(len(rows)+1):
            if i in probes:
                history.append({"n":i,"bytes":capacity(field),"old":measure(field,probes[0]),
                                "current":measure(field,probes[i])})
            if i<len(rows):
                observe(field,rows[i],kind,i,len(rows))
        resumed=None
        if not isinstance(field,JointSurface):
            assert beginning==capacity(field)
            dest=out/f"{label}-{kind}.npz"
            continuing=np.random.default_rng([seed,53005])
            sample_size=min(32,len(rows[-1].base))
            move(rows[0].base,continuing,sample_size)
            np.savez_compressed(dest,**field.state_dict(),
                                candidate_rng=np.asarray(json.dumps(continuing.bit_generator.state)))
            clone=factory(kind)
            restored=np.random.default_rng()
            with np.load(dest) as source:
                restored.bit_generator.state=json.loads(source["candidate_rng"].item())
                clone.load_state_dict({name:source[name] for name in source.files if name!="candidate_rng"})
            assert np.array_equal(forecast(field,probes[0]),forecast(clone,probes[0]))
            proposal1=move(rows[-1].base,continuing,sample_size)
            proposal2=move(rows[-1].base,restored,sample_size)
            assert all(np.array_equal(a,b) for a,b in zip(proposal1,proposal2,strict=True))
            assert field.predict_delta(rows[-1].base,*proposal1)==clone.predict_delta(rows[-1].base,*proposal2)
            for model in (field,clone):
                observe(model,rows[-1],kind,len(rows)-1,len(rows))
            resumed=all(np.array_equal(value,clone.state_dict()[key]) for key,value in field.state_dict().items())
            assert resumed
        results.append({"panel":label,"method":kind,"dim":len(rows[0].base),"initial_bytes":beginning,
                        "history":history,"resume_equal":resumed})
    return results


def range_measures(base,moved,probes,projection,widths,real_scale):
    midpoint=base.astype(float)/7.5-1.
    center=projection@(moved.astype(float)/7.5-1)
    move_axes=np.flatnonzero(moved!=base)
    points=probes.astype(float)/7.5-1.
    directions=points-moved/7.5+1.
    z=points@projection.T
    distance=np.linalg.norm(directions,axis=1)
    latent=np.linalg.norm(z-center,axis=1)
    actual=np.linalg.norm((probes.astype(float)-moved)*real_scale,axis=1)
    aligned=moved.astype(float)/7.5-1.-midpoint
    quotient=np.maximum(np.linalg.norm(aligned)*distance,1e-9)
    cosine=np.abs(directions@aligned)/quotient
    shapes={}
    for name,width,compact in (("wide",widths[0],False),("medium",widths[1],False),
                               ("narrow",widths[2],False),("compact",widths[1],True)):
        f=RangeField(projection,center[None,:],[width],compact=compact)
        f.update(base,move_axes,moved[move_axes],1.)
        # Compare relative changes using the same landscape reference point.
        energy=np.asarray([f.energy(q)-f.energy(base) for q in probes])
        shapes[name]=energy
    res={}
    for name,values in shapes.items():
        info={}
        for key,d in (("normalized_l2",distance),("real_l2",actual),("latent_l2",latent)):
            lo,hi=np.quantile(d,[.25,.75])
            close=np.abs(values[d<=lo]).mean()
            far=np.abs(values[d>=hi]).mean()
            info[key]={"near":float(close),"far":float(far),"ratio":float(far/close) if close>1e-10 else None}
        res[name]=info
    return res,{"l0":np.count_nonzero(probes!=moved,axis=1),"normalized_l2":distance,"real_l2":actual,
                "projected_l2":latent,"abs_cosine":cosine,**shapes}


def hash_spill(dim, seed, width):
    field=CompactField(np.zeros(dim,dtype=int),64,seed=seed,joint=False,bandwidths=[width]*3)
    base=np.full(dim,8,dtype=np.int8)
    field.update(base,np.array([0]),np.array([11],dtype=np.int8),1.)
    axes=np.arange(1,min(dim,4097))
    leakage=np.abs([field.predict_delta(base,np.asarray([a]),np.array([11],dtype=np.int8)) for a in axes])
    centers=(_hash(np.arange(dim,dtype=np.uint64))%16).astype(float)/7.5-1.
    change=np.exp(-.5*((11/7.5-1.-centers)/width)**2)-np.exp(-.5*((8/7.5-1.-centers)/width)**2)
    independent=np.zeros(dim)
    independent[0]=change[0]/(change[0]**2+.05)
    unshared=independent[axes]*change[axes]
    return {"tested_disjoint_axes":len(axes),"hashed_nonzero":int(np.count_nonzero(leakage>1e-12)),
            "hashed_mean_abs":float(leakage.mean()),"unshared_nonzero":int(np.count_nonzero(unshared)),
            "unshared_mean_abs":float(np.abs(unshared).mean())}


def matrix_scales():
    import torch

    ref=json.loads((ROOT/"configs/experiments/E000.json").read_text())
    torch.manual_seed(0)
    model=legacy.old.Decoder(**ref["model"])
    values=legacy.old.DiscreteWeights(model,-8,7).scales
    return np.concatenate([np.full(p.numel(),values[name]) for name,p in model.named_parameters() if name in values])


def real_range(observations, seed, config, scales):
    initial=observations[0]
    base=initial.base
    revised=base.copy()
    revised[initial.axes]=initial.codes
    sizes=(1,8,32,128,256,512,1024)
    rng=np.random.default_rng([seed,53011])
    candidates=[]
    for i in range(config["range_probe_count"]):
        n=sizes[i%len(sizes)]
        a,q=move(revised,rng,min(n,len(base)))
        candidate=revised.copy()
        candidate[a]=q
        candidates.append(candidate)
    return range_measures(base,revised,np.stack(candidates),projections(len(base),seed,config["projection_rank"]),
                          config["widths"],scales)


def durable(config,out):
    rows,probes=synthetic_panel(config["pilot_seed"],True,[0,128,512,config["durability_observations"]])
    factory=make_factory(rows,config["pilot_seed"],config)
    results={}
    for kind in ("range-fixed","range-compact","range-mixed","mixture","basis"):
        field=factory(kind)
        cap=capacity(field)
        for i,row in enumerate(rows):
            observe(field,row,kind,i,len(rows))
            assert capacity(field)==cap
        results[kind]={"bytes":cap,"n":len(rows),"forecast":measure(field,probes[0])}
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","synthetic","real"))
    parser.add_argument("--drive-root",type=Path)
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    parser.add_argument("--allow-staged",action="store_true")
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/experiments/E530.json").read_text())
    smoke=args.mode=="smoke"
    if smoke:
        config=config|{"budgets":[0,8,16,32],"durability_observations":64,"seeds":[530]}
    now=datetime.now(timezone.utc)
    out=args.output_root/"E530"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"mode":args.mode,"plan":config,"allow_staged":args.allow_staged})
    metadata={"status":"running","device":"cpu","numpy":np.__version__,"platform":platform.platform(),
              "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
    write_json(out/"metadata.json",metadata)
    summaries=[]
    try:
        if args.mode in ("smoke","synthetic"):
            for seed,moving in itertools.product(config["seeds"],(False,True)):
                observations,held=synthetic_panel(seed,moving,config["budgets"])
                label=f"synthetic-{seed}-{'moving' if moving else 'fixed'}"
                summaries.extend(run_retention(observations,held,seed,config,out,label,args.allow_staged))
                print(f"Completed {label}",flush=True)
            base=np.array([1,1],dtype=np.int8)
            moved=np.array([8,8],dtype=np.int8)
            grid=np.array(list(itertools.product(range(16),repeat=2)),dtype=np.int8)
            result,profile=range_measures(base,moved,grid,np.eye(2),config["widths"],.0625)
            np.savez_compressed(out/"synthetic-range.npz",grid=grid,**profile)
            write_json(out/"range-summary.json",result)
            write_json(out/"durable.json",durable(config,out))
        if args.mode=="real":
            filename,digest=config["source_archive"]
            path=args.drive_root/"runs"/"E523"/filename
            if archive_digest(path)!=digest:
                raise ValueError("Archived E523 observation digest changed")
            scales=matrix_scales()
            profiles={}
            with ZipFile(path) as source:
                for seed,task,regime in itertools.product(config["seeds"],("D1","D3"),("fixed","minibatch")):
                    label=f"{task}-s{seed}-{regime}"
                    observations,held,member=load_panel(source,label)
                    if regime=="fixed":
                        result, details=real_range(observations,seed,config,scales)
                        profiles[label]=result
                        np.savez_compressed(out/f"{label}-range.npz",**details)
                        write_json(out/"range-summary.json",profiles)
                    summaries.extend(r|{"source":member} for r in run_retention(observations,held,seed,config,out,label,args.allow_staged))
                    write_json(out/"summary.json",summaries)
                    print(f"Completed {label}",flush=True)
            write_json(out/"hash-spill.json",hash_spill(len(scales),config["pilot_seed"],config["widths"][1]))
        write_json(out/"summary.json",summaries)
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
