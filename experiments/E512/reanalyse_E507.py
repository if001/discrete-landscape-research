"""Recompute E507 phase-specific coverage and changes from the archived trace."""

import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

EXPECTED="2219c72754fde3137f23171f450f980e74aec0c2faee50bdd9f1f27acba64fb6"


def correlation(x,y):
    if len(x)<3 or not x.std() or not y.std():
        return None
    return float(spearmanr(x,y).statistic)


def group_summary(visit,changes,displacement,movement,flips,ends):
    observed=visit>0
    touched=changes>0
    return {"observed_fraction":float(observed.mean()),"change_fraction":float(touched.mean()),
            "observed_unchanged_fraction":float((observed&~touched).mean()),
            "changes_per_opportunity":float(changes.sum()/max(1,visit.sum())),
            "mean_abs_displacement":float(np.mean(np.abs(displacement))),
            "mean_abs_movement":float(movement.mean()),"sign_flips":int(flips.sum()),
            "endpoint_fraction":float(ends.mean()),"visit_change_spearman":correlation(visit,changes)}


def replay_case(z, name, metadata, radius):
    size=metadata["lattice"]["ends"][-1]
    levels=metadata["lattice"]["bounds"][1]-metadata["lattice"]["bounds"][0]+1
    numeric=np.linspace(-radius,radius,levels)
    with np.load(io.BytesIO(z.read(name+"weight-activity.npz"))) as data:
        initial=data["0_code_index"]
        cuts={i:data[f"{i}_code_index"] for i in (128,512)}
        expected={i:data[f"{i}_changes"] for i in (128,512)}
    current=initial.copy()
    counts=np.zeros(size,dtype=np.int32)
    assessed=np.zeros(size,dtype=np.int32)
    moves=np.zeros(size,dtype=float)
    flips=np.zeros(size,dtype=np.int32)
    prior={k:v.copy() for k,v in {"count":counts,"visits":assessed,"moves":moves,"flips":flips}.items()}
    prior_code=current.copy()
    strata={"all":slice(None)}
    start=0
    for parameter,end in zip(metadata["lattice"]["names"],metadata["lattice"]["ends"],strict=True):
        strata[parameter]=slice(start,end)
        start=end
    rows={}
    with z.open(name+"observations.jsonl.gz") as member,gzip.GzipFile(fileobj=member) as file:
        for iteration,line in enumerate(file,1):
            obs=json.loads(line)
            assert obs["step"]==iteration
            for item in obs["candidates"]:
                assessed[item["axes"]]+=1
            if obs["accepted_axes"]:
                best=min(obs["candidates"],key=lambda c:c["loss"])
                axes=best["axes"]
                codes=best["codes"]
                old=current[axes]
                assert np.array_equal(old,best["old_codes"])
                moves[axes]+=np.abs(numeric[codes]-numeric[old])
                flips[axes]+=(numeric[codes]*numeric[old]<0)
                counts[axes]+=1
                current[axes]=codes
            if iteration in cuts:
                assert np.array_equal(current,cuts[iteration]) and np.array_equal(counts,expected[iteration])
                period={"visits":assessed-prior["visits"],"count":counts-prior["count"],"moves":moves-prior["moves"],
                        "flips":flips-prior["flips"]}
                local={}
                for key, subset in strata.items():
                    local[key]=group_summary(period["visits"][subset],period["count"][subset],
                                             (numeric[current]-numeric[prior_code])[subset],period["moves"][subset],
                                             period["flips"][subset],((current==0)|(current==levels-1))[subset])
                rows[str(iteration)]=local
                prior={"visits":assessed.copy(),"count":counts.copy(),"moves":moves.copy(),"flips":flips.copy()}
                prior_code=current.copy()
                if iteration==128:
                    early=period["count"]
                else:
                    rows["early_to_late_change_rank_correlation"]=correlation(early,period["count"])
                    correlations={}
                    probes=metadata["probes"]["512"]
                    for category in ("activation","absolute_loss_difference_per_weight"):
                        split=[p for p in probes if p[category] is not None]
                        values=np.asarray([p[category] for p in split])
                        observations=np.asarray([period["count"][p["flat"]] for p in split])
                        correlations[category]={"n":len(values),"missing":len(probes)-len(values),
                                                "spearman":correlation(values,observations)}
                    rows["probe_correlations"]=correlations
    assert iteration==512
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with args.archive.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest()!=EXPECTED:
            raise ValueError("E507 archive does not match the reported experiment")
    with zipfile.ZipFile(args.archive) as archive:
        rows=[]
        for reference in archive.namelist():
            if not reference.endswith("/result.json"):
                continue
            result=json.loads(archive.read(reference))
            if result["phases"][-1]["step"]!=512:
                continue
            rows.append({"dataset":result["dataset"],"precision":result["precision"],"seed":result["seed"],
                         "metrics":replay_case(archive,reference.removesuffix("result.json"),result,7.)})
    if len(rows)!=24:
        raise ValueError(f"Expected 24 complete E507 settings, found {len(rows)}")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as file:
        json.dump({"source_sha256":EXPECTED,"cases":rows},file,indent=2,allow_nan=False)
    print(args.output.resolve())


if __name__=="__main__":
    main()
