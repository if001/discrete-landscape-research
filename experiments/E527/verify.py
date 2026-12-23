"""Audit fixed budgets and replay E527 checkpoints after locking comparisons."""

import argparse
import gzip
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E505 import run as legacy
from experiments.E525.run import dataset_set,lattice_for
from landscape.panels import write_json


def verify(run,decision):
    if run.name not in decision["runs"]:
        raise ValueError("Run must be locked by the E527 comparison")
    config=json.loads((run/"config.json").read_text())
    learning,ref=config["learning"],config["reference"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.manual_seed(0)
    source=legacy.old.Decoder(**ref["model"])
    scales,centers=lattice_for(source,legacy.old.DiscreteWeights(source,*learning["int4_bounds"]).scales,False)
    prepared={}
    rows=[]
    for row in json.loads((run/"summary.json").read_text()):
        task,seed,method=row["dataset"],row["seed"],row["method"]
        if task not in prepared:
            prepared[task]=dataset_set(task,learning,ref)[0]
        data=prepared[task]
        torch.manual_seed(seed)
        initial=legacy.old.Decoder(**ref["model"])
        _,integer,_=legacy.build_arm("rbf",initial,scales,centers,learning,ref)
        current=legacy.MutableCodes(integer).current
        case=run/f"{task}-seed-{seed}"/method
        count=0
        query_total=0
        reserved=set(row["reserved"])
        with gzip.open(case/"observations.jsonl.gz","rt") as trace:
            for i,line in enumerate(trace,1):
                item=json.loads(line)
                n=len(item["candidates"])
                assert item["step"]==i and item["forwards"]==(n+1)*len(item["train_indices"])
                assert reserved.isdisjoint(np.asarray(item["train_indices"]).ravel())
                observed=np.asarray(item["observations"])
                assert observed.shape==(n,len(item["train_indices"]))
                deltas=observed.mean(axis=1)
                np.testing.assert_allclose(deltas,[c["delta"] for c in item["candidates"]],atol=1e-12,rtol=0)
                best=item["candidates"][int(np.argmin(deltas))]
                assert item["accepted_axes"]==(best["axes"] if deltas.min()<0 else [])
                if item["accepted_axes"]:
                    current[np.asarray(best["axes"],dtype=np.intp)]=best["codes"]
                count+=item["forwards"]
                query_total+=n
        assert count==decision["forward_budget"]==row["forwards"] and query_total==row["candidate_queries"]
        end=torch.load(case/"end-state.pt",weights_only=True)["codes"]
        truth=np.concatenate([end[name].numpy().reshape(-1) for name in integer.names]).astype(np.int16)-integer.bounds[0]
        assert np.array_equal(current,truth),case
        validation=legacy.assess_codes("rbf",initial,end,scales,centers,integer.bounds,data["validation"],learning["batch_size"])
        assert abs(validation["nll"]-row["validation"]["nll"])<1e-6 and validation["accuracy"]==row["validation"]["accuracy"]
        test=legacy.assess_codes("rbf",initial,end,scales,centers,integer.bounds,data["test"],learning["batch_size"])
        rows.append({"run":run.name,"dataset":task,"seed":seed,"method":method,"exact_end":True,"forwards":count,
                     "validation_error":abs(validation["nll"]-row["validation"]["nll"]),"test":test})
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision",type=Path,required=True)
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    decision=json.loads(args.decision.read_text())
    out=args.output_root/"E527"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"summary.json",[result for run in args.runs for result in verify(run,decision)])
    print(out.resolve(),flush=True)
