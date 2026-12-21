"""Post-selection diagnostic of token class and within-class identification."""

import argparse
import json
import sys
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.E501 import run as base
from landscape.learning import IntegerState
from landscape.panels import sha256,write_json


@torch.no_grad()
def diagnose(model, rows, flags, targets, batch_size):
    model.eval()
    count=correct=0
    legal_mass=nll=0.
    low,high=targets
    for batch,tags in zip(rows.split(batch_size),torch.from_numpy(flags).split(batch_size),strict=True):
        mask=tags[:,1:,0]>=4
        labels=batch[:,1:][mask]
        if not len(labels):
            continue
        assert ((labels>=low)&(labels<high)).all()
        scores=model(batch[:,:-1])[mask]
        legal=scores[:,low:high]
        log_norm=legal.logsumexp(-1)
        valid_logmass=log_norm-scores.logsumexp(-1)
        correct+=int((legal.argmax(-1)+low==labels).sum())
        nll+=float((log_norm-legal.gather(1,(labels-low)[:,None]).squeeze(1)).sum())
        legal_mass+=float(valid_logmass.exp().sum())
        count+=len(labels)
    return {"tokens":count,"legal_accuracy":correct/count,"legal_nll":nll/count,"legal_probability_mass":legal_mass/count}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--runs",nargs="+",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    now=datetime.now(timezone.utc)
    out=args.output_root/"E513"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}_choice"
    out.mkdir(parents=True)
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "sources":[r.name for r in args.runs],"started_at":now.isoformat(),"device":"cpu","torch":torch.__version__}
    write_json(out/"metadata.json",meta)
    try:
        results=[]
        for run in args.runs:
            cfg=json.loads((run/"config.json").read_text())
            setup=json.loads((run/"lattice.json").read_text())
            token_rows={}
            for kind in cfg["plan"]["datasets"]:
                with np.load(run/(kind+"-data.npz")) as data:
                    token_rows[kind]=(torch.from_numpy(data["test_tokens"]),data["test_labels"])
            for row in json.loads((run/"summary.json").read_text())["results"]:
                kind,seed,method=(row[k] for k in ("dataset","seed","method"))
                checkpoint=run/kind/f"seed-{seed}"/method/"selected.pt"
                assert sha256(checkpoint.read_bytes())==row["checkpoint_sha256"]
                state=torch.load(checkpoint,weights_only=True)
                model=base.Decoder(**cfg["reference"]["model"])
                if method=="fp32":
                    model.load_state_dict(state)
                else:
                    model.load_state_dict(torch.load(run/f"seed-{seed}-fixed.pt",weights_only=True),strict=False)
                    model=IntegerState(model,state,setup["scales"],setup["bounds"]).model
                targets=(4,8) if kind=="D3" else (0,8)
                score=diagnose(model,*token_rows[kind],targets,cfg["base"]["batch_size"])
                results.append({"dataset":kind,"seed":seed,"method":method,"targets":list(range(*targets)),
                                "forwards":(len(token_rows[kind][0])+cfg["base"]["batch_size"]-1)//cfg["base"]["batch_size"],
                                **score})
        write_json(out/"summary.json",{"results":results})
        meta["status"]="completed"
    except BaseException as exc:
        meta.update(status="failed",error=repr(exc))
        raise
    finally:
        meta["ended_at"]=datetime.now(timezone.utc).isoformat()
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
