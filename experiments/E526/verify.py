"""Replay E526 decisions and assess validation-locked final states."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E505 import run as legacy
from experiments.E513.run import targeted
from experiments.E514.run import write_json
from experiments.E525.run import dataset_set, lattice_for


def checked_run(run, decision):
    resolved=json.loads((run/"config.json").read_text())
    rows=json.loads((run/"summary.json").read_text())
    if run.name not in decision["sources"]:
        raise ValueError("Run is not in the recorded confirmation decision")
    if (run/"locked-test.json").exists():
        raise FileExistsError(run/"locked-test.json")
    learning,ref=resolved["learning"],resolved["reference"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    calibration=legacy.old.Decoder(**ref["model"])
    matrix=legacy.old.DiscreteWeights(calibration,*learning["int4_bounds"]).scales
    scales,centers=lattice_for(calibration,matrix,False)
    result=[]
    for row in rows:
        dataset,seed=row["dataset"],row["seed"]
        torch.manual_seed(seed)
        initial=legacy.old.Decoder(**ref["model"])
        _,integer,_=legacy.build_arm("rbf",initial,scales,centers,learning,ref)
        origin=legacy.MutableCodes(integer).current
        case=run/row["case"]
        counts=[]
        with gzip.open(case/"observations.jsonl.gz","rt") as trace:
            for step,line in enumerate(trace,1):
                record=json.loads(line)
                assert record["step"]==step and record["forwards"]==1+len(record["candidates"])
                for cand in record["candidates"]:
                    axes=np.asarray(cand["axes"],dtype=np.intp)
                    codes=np.asarray(cand["codes"],dtype=np.int16)
                    assert (0<=codes).all() and (codes<=15).all() and (origin[axes]!=codes).all()
                    assert len(axes)==cand["l0"]==row["l0"]
                best=min(record["candidates"],key=lambda cand:cand["delta"])
                assert record["accepted_axes"]==(best["axes"] if best["delta"]<0 else [])
                if record["accepted_axes"]:
                    origin[np.asarray(best["axes"],dtype=np.intp)]=best["codes"]
                counts.append(record["forwards"])
        end=torch.load(case/"end-state.pt",weights_only=True)["codes"]
        final=np.concatenate([end[name].numpy().reshape(-1) for name in integer.names]).astype(np.int16)-integer.bounds[0]
        assert np.array_equal(origin,final),case
        assert sum(counts)==row["forwards"]==decision["forward_budget"],case
        assert row["observations"]==sum(counts)-len(counts),case
        data, tags=dataset_set(dataset,learning,ref)
        validation=legacy.assess_codes("rbf",initial,end,scales,centers,integer.bounds,data["validation"],learning["batch_size"])
        expected=row["validation"][-1]
        assert abs(validation["nll"]-expected["nll"])<1e-6 and validation["accuracy"]==expected["accuracy"],case
        test=legacy.assess_codes("rbf",initial,end,scales,centers,integer.bounds,data["test"],learning["batch_size"])
        if tags is not None:
            from landscape.learning import IntegerState

            model=IntegerState(initial,end,scales,integer.bounds,centers).model
            test["context"]=targeted(model,data["test"],tags["test"],learning["batch_size"])
        result.append({"dataset":dataset,"seed":seed,"arm":row["arm"],"l0":row["l0"],"exact_end":True,
                       "forward_count":sum(counts),"validation_error":abs(validation["nll"]-expected["nll"]),"test":test})
    write_json(run/"locked-test.json",result)
    return {"run":run.name,"cases":len(result),"max_validation_error":max(r["validation_error"] for r in result)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision",type=Path,required=True)
    parser.add_argument("runs",nargs="+",type=Path)
    args=parser.parse_args()
    locked=json.loads(args.decision.read_text())
    for path in args.runs:
        print(json.dumps(checked_run(path,locked)),flush=True)
