"""Evaluate locked E528 moves on held-out contextual prediction and paired inputs."""

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime,timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

from experiments.E513.probe_choices import diagnose
from experiments.E513.run import targeted
from experiments.E520.checkpoints import archive_digest
from experiments.E525.run import dataset_set
from experiments.E525.verify import locked_pairs,pair_following
from experiments.E526.replay import source_states
from experiments.E526.run import files
from landscape.panels import write_json


def measure(model,data,tags,pairs,task,batch_size):
    bounds=(4,8) if task=="D3" else (0,8)
    return {"context":targeted(model,data,tags,batch_size),
            "choices":diagnose(model,data,tags,bounds,batch_size),
            "paired":pair_following(model,pairs,bounds,batch_size)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    previous=args.drive_root/"runs"/"E528"/"E528-constraint-and-direction-20261223T132551Z_b6aea6ce.zip"
    expected="fcb33377fd3175e5bf588abe04e29b6c6fbacf4cb8defddb1920c4e1f76e35d6"
    if archive_digest(previous)!=expected:
        raise ValueError("E528 candidate archive did not match")
    plan,learning,ref,_=files()
    filename,digest=plan["source_archives"]["d34"]
    archive=args.drive_root/"runs"/"E525"/filename
    if archive_digest(archive)!=digest:
        raise ValueError("E525 checkpoint archive did not match")
    torch.set_num_threads(ref["cpu_threads"])
    modes=("S0","S1-magnitude","S2-4","S5-shuffle")
    out=args.output_root/"E528"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    settings={"source":previous.name,"sha256":expected,"controls":modes,"held_split":"test","cost":"signal-cost-matched"}
    write_json(out/"config.json",settings)
    with ZipFile(previous) as original,ZipFile(archive) as checkpoints:
        candidates={}
        for member in original.namelist():
            if not member.endswith("/summary.json"):
                continue
            for r in json.loads(original.read(member)):
                if r.get("dataset") in ("D3","D4") and len(r["direction_results"])>=7:
                    candidates.setdefault((r["dataset"],r["seed"],r["step"]),[]).append(r)
        results=[]
        for task in ("D3","D4"):
            dataset,tags=dataset_set(task,learning,ref)
            paired=locked_pairs(task,dataset,tags)
            for seed in range(3):
                state,anchors,_,_,_=source_states(checkpoints,task,seed,plan["source_method"],plan["checkpoint_steps"])
                for step,base in anchors.items():
                    state.set(np.arange(len(base)),base,accepted=True)
                    model=state.integer.model
                    references=measure(model,dataset["test"],tags["test"],paired,task,learning["batch_size"])
                    for row in candidates[task,seed,step]:
                        for signal in row["direction_results"]:
                            if signal["method"] not in modes:
                                continue
                            take=signal["paying_for_signal_candidates"]
                            chosen=min(signal["moves"][:take],key=lambda x:x["source"])
                            axes=np.asarray(chosen["axes"],dtype=np.intp)
                            state.set(axes,chosen["codes"])
                            try:
                                measured=measure(model,dataset["test"],tags["test"],paired,task,learning["batch_size"])
                            finally:
                                state.set(axes,base[axes])
                            results.append({"dataset":task,"seed":seed,"step":step,"projection":row["projection"],
                                            "method":signal["method"],"reference":references,"after":measured,
                                            "source_move":chosen,"fit_budget":signal["comparison_ceiling"]})
                print(f"Completed {task} {seed} context",flush=True)
    write_json(out/"summary.json",results)
    write_json(out/"metadata.json",{"status":"completed","device":"cpu","torch":torch.__version__,
               "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()})
    print(out.resolve(),flush=True)
