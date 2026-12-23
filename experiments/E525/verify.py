"""Check validation against stored states, then assess locked test runs."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))
from experiments.E505 import run as legacy
from experiments.E513.probe_choices import diagnose
from experiments.E513.run import ngram,targeted
from experiments.E514.run import write_json
from experiments.E525.run import dataset_set
from landscape.learning import IntegerState
from landscape.panels import sha256


def evaluate_directory(directory,allow_test=False):
    config=json.loads((directory/"config.json").read_text())
    lattice=json.loads((directory/"lattice.json").read_text())
    stored=json.loads((directory/"summary.json").read_text())
    meta=json.loads((directory/"metadata.json").read_text())
    if meta["status"]!="completed" or stored["test_evaluated"]:
        raise ValueError(f"Not a completed, blinded training run: {directory}")
    learning,ref=config["learning"],config["reference"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    error=[]
    rows=[]
    splits={}
    short={}
    for row in stored["results"]:
        method,seed,task=(row[k] for k in ("method","seed","dataset"))
        case=directory/task/f"seed-{seed}"/method
        cp=case/"selected.pt"
        assert sha256(cp.read_bytes())==row["checkpoint_sha256"],case
        state=torch.load(cp,weights_only=True)
        torch.manual_seed(seed)
        initial=legacy.old.Decoder(**ref["model"])
        initial.load_state_dict(torch.load(directory/f"seed-{seed}-fixed.pt",weights_only=True),strict=False)
        if task not in splits:
            splits[task]=dataset_set(task,learning,ref)
        data,tags=splits[task]
        scales,centers,bounds=(lattice[k] for k in ("scales","centers","bounds"))
        replay=legacy.assess_codes(method,initial,state,scales,centers,bounds,data["validation"],learning["batch_size"])
        error.append(abs(replay["nll"]-row["selected"]["nll"]))
        assert error[-1]<1e-6 and replay["accuracy"]==row["selected"]["accuracy"],case
        cumulative={0:(0,0)}
        observed=set()
        with gzip.open(case/"observations.jsonl.gz","rt") as log:
            for i,line in enumerate(log,1):
                step=json.loads(line)
                assert i==step["step"]
                if not config["arguments"]["matrix"]:
                    assert set(step["batch"]).isdisjoint(row["locked_probe_indices"])
                cumulative[i]=tuple(previous+step[key] for previous,key in zip(cumulative[i-1],("forwards","backwards"),strict=True))
                for c in step.get("candidates",[]):
                    observed.update(c["axes"])
        assert len(cumulative)==row["steps"]+1
        assert cumulative[row["steps"]]==(row["forwards"],row["backwards"])
        assert len(observed)==row["observed_axes"]
        for result in row["validation"]:
            assert cumulative[result["step"]]==(result["forwards"],result["backwards"])
        if method.startswith("compact"):
            end=torch.load(case/"end-state.pt",weights_only=True)
            assert set(end["field"])=={"axis_group","group_norm","edges","directions","direction_values","active","coefficients","scale_ids","bandwidths"}
            assert sum(v.numel()*v.element_size() for v in end["field"].values())==row["field_bytes"]
        if allow_test:
            test=legacy.assess_codes(method,initial,state,scales,centers,bounds,data["test"],learning["batch_size"])
            result={"dataset":task,"seed":seed,"method":method,"selected_step":row["selected"]["step"],
                    "training_forwards":row["forwards"],"matrix":config["arguments"]["matrix"],"test":test,
                    "checkpoint_sha256":row["checkpoint_sha256"]}
            if tags is not None:
                if method=="fp32":
                    initial.load_state_dict(state)
                    model=initial
                else:
                    model=IntegerState(initial,state,scales,bounds,centers).model
                result["context"]=targeted(model,data["test"],tags["test"],learning["batch_size"])
                result["choices"]=diagnose(model,data["test"],tags["test"],(4,8) if task=="D3" else (0,8),learning["batch_size"])
                result["extra_test_forwards"]=2*((len(data["test"])+learning["batch_size"]-1)//learning["batch_size"])
                if task not in short:
                    short[task]={n:ngram(data["train"].numpy(),data["test"].numpy(),tags["test"],n,
                                      ref["model"]["vocab"],tags["train"][:,:,0]>0) for n in (1,2,4)}
            rows.append(result)
    if allow_test:
        dest=directory/"locked-test.json"
        if dest.exists():
            raise FileExistsError(dest)
        write_json(dest,{"results":rows,"short_context":short})
    return {"run":directory.name,"confirmed":len(error),"max_validation_nll_difference":max(error,default=0.),
            "evaluated_test":allow_test}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path,nargs="+")
    p.add_argument("--locked-manifest",type=Path)
    args=p.parse_args()
    allow=set(json.loads(args.locked_manifest.read_text())["test_run_ids"]) if args.locked_manifest else set()
    for path in args.runs:
        print(json.dumps(evaluate_directory(path,path.name in allow)),flush=True)


if __name__=="__main__":
    main()
