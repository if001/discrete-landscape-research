"""Short closed-loop check of fixed-capacity field selection."""

import argparse
import gzip
import itertools
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E505 import run as legacy
from experiments.E515.run import move
from experiments.E520.run import candidate_key
from experiments.E525.run import dataset_set,lattice_for
from experiments.E526.run import files,observe,scores,update
from experiments.E529.real import compact_at_byte_limit,structured_directions
from landscape.basis_field import BasisField
from landscape.energy_proposals import choose
from landscape.field_grouping import groups_for,group_index
from landscape.mixture_field import MixtureField
from landscape.panels import write_json


def candidates(base, groups, rng, count=32):
    proposals={}
    labels=len(groups)
    for i in range(count):
        kind=i%4
        while True:
            if kind==0:
                axes,codes=move(base,rng,1)
            elif kind in (1,2):
                slots=rng.choice(labels,kind,replace=False)
                neighborhood=np.concatenate([groups[j] for j in slots])
                local,codes=move(base[neighborhood],rng,min(128,len(neighborhood)))
                axes=neighborhood[local]
            else:
                axes,codes=move(base,rng,128)
            order=np.argsort(axes)
            axes,codes=axes[order],codes[order]
            key=candidate_key(axes,codes)
            if key not in proposals:
                proposals[key]=(axes,codes,kind)
                break
    return list(proposals.values())


def trial(task,seed,method,limit,learning,ref,out):
    torch.manual_seed(0)
    calibration=legacy.old.Decoder(**ref["model"])
    scales,centers=lattice_for(calibration,legacy.old.DiscreteWeights(calibration,*learning["int4_bounds"]).scales,False)
    torch.manual_seed(seed)
    initial=legacy.old.Decoder(**ref["model"])
    model,integer,_=legacy.build_arm("rbf",initial,scales,centers,learning,ref)
    state=legacy.MutableCodes(integer)
    data,_=dataset_set(task,learning,ref)
    groups=groups_for(integer.names,[integer.codes[n].numel() for n in integer.names],"function")
    g=group_index(groups,len(state.current))
    params=structured_directions(integer,2)
    mixed=MixtureField(params,4,np.random.default_rng([seed,52916]),heterogenous=True,temperature=.01)
    variants={"zero":None,"basis":BasisField(params),"mixture":mixed,
              "compact":compact_at_byte_limit(g,mixed.state_bytes(),seed),
              "compact-reset":compact_at_byte_limit(g,mixed.state_bytes(),seed)}
    field=variants[method]
    initial_bytes=field.state_bytes() if field is not None else 0
    batch_rng=np.random.default_rng([seed,52920])
    proposal_rng=np.random.default_rng([seed,52921])
    policy_rng=np.random.default_rng([seed,52922])
    start=perf_counter()
    out.mkdir(parents=True)
    with gzip.open(out/"observations.jsonl.gz","wt",compresslevel=3) as log:
        for step in range(limit):
            base=state.current.astype(np.int8)
            if method=="compact-reset":
                field.reset()
            pool=candidates(base,list(groups.values()),proposal_rng)
            estimates=scores(field,base,pool)
            rng=choose(estimates,4,"gibbs-mix",policy_rng)
            queried=[pool[i] for i in rng]
            idx=batch_rng.choice(len(data["train"]),learning["batch_size"],replace=False)
            values=observe(state,data["train"][idx],queried)
            for (a,q,_), value in zip(queried,values,strict=True):
                if isinstance(field,(BasisField,MixtureField)):
                    field.update(base,a,q,value)
                else:
                    update(field,base,a,q,value)
            best=int(np.argmin(values))
            accept=bool(values[best]<0)
            if accept:
                a,q,_=queried[best]
                state.set(a,q,accepted=True)
            log.write(json.dumps({"step":step+1,"batch_indices":idx.tolist(),"forwards":5,"accepted":best if accept else None,
                                  "candidates":[{"axes":a.tolist(),"codes":q.tolist(),"category":kind,"delta":float(delta)}
                                                for (a,q,kind),delta in zip(queried,values,strict=True)]})+"\n")
    final_bytes=field.state_bytes() if field is not None else 0
    assert initial_bytes==final_bytes
    torch.save({"codes":integer.codes,"field":None if field is None else {k:torch.from_numpy(v) for k,v in field.state_dict().items()}},
               out/"end-state.pt")
    return {"dataset":task,"seed":seed,"method":method,"forwards":5*limit,"state_bytes":final_bytes,
            "validation":legacy.old.metrics(model,data["validation"],learning["batch_size"]),"elapsed":perf_counter()-start}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--tasks",nargs="+",default=["D1","D2","D3","D4"])
    parser.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    _,learning,ref,_=files()
    torch.set_num_threads(ref["cpu_threads"])
    out=args.output_root/"E529"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    config=vars(args)|{"output_root":str(args.output_root)}
    write_json(out/"config.json",{"arguments":config,"learning":learning,"reference":ref})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip(),
          "device":"cpu","numpy":np.__version__,"torch":torch.__version__}
    write_json(out/"metadata.json",meta)
    results=[]
    try:
        tasks,seeds,steps=(["D1"],[529],4) if args.smoke else (args.tasks,args.seeds,32)
        for task,seed,method in itertools.product(tasks,seeds,("zero","compact","compact-reset","basis","mixture")):
            results.append(trial(task,seed,method,steps,learning,ref,out/f"{task}-seed-{seed}"/method))
            write_json(out/"summary.json",results)
            print(f"Completed {task} {seed} {method}",flush=True)
        meta["status"]="completed"
    except BaseException as error:
        meta.update(status="failed",error=repr(error))
        raise
    finally:
        write_json(out/"metadata.json",meta)
    print(out.resolve())
