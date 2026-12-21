"""Re-score E503's fixed-grid observation masks with E509 width schedules."""

import argparse
import itertools
import json
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.E508.run import error_scores
from experiments.E509.run import schedule,surface
from landscape.panels import sha256,write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--grids",type=Path,required=True)
    p.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=p.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E509.json").read_text())
    settings=json.loads((ROOT/plan["e505_config"]).read_text())
    if sha256(args.archive.read_bytes())!=plan["e503_sha256"]:
        raise ValueError("E503 archive checksum mismatch")
    with zipfile.ZipFile(args.archive) as archive:
        masks=json.loads(archive.read(plan["e503_run"]+"/fixed.json"))
    with zipfile.ZipFile(args.grids) as z:
        import io
        with np.load(io.BytesIO(z.read("two.npz"))) as data:
            grids={f"E202/{key}":(data[key].ravel(),np.array(list(itertools.product(range(16),repeat=2)))) for key in data.files}
        panels=json.loads(z.read("panels.json"))["panels"]
        with np.load(io.BytesIO(z.read("four.npz"))) as data:
            for key in data.files:
                grids[f"E401/{key}"]=data[key].ravel(), np.array(list(itertools.product(*panels[key]["states"])))+8
    moments={}
    for item in masks:
        if item["method"]=="sequential":
            moments.setdefault((item["surface"],item["mask_seed"]),[]).append(item)
    now=datetime.now(timezone.utc)
    out=args.output_root/"E509"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","grids_sha256":sha256(args.grids.read_bytes()),"masks_archive_sha256":plan["e503_sha256"]}
    write_json(out/"metadata.json",meta)
    write_json(out/"config.json",{"width_conditions":plan["pilot_methods"],"surface_settings":settings})
    start=perf_counter()
    try:
        results=[]
        for (name,seed),stages in moments.items():
            values,points=grids[name]
            hold=stages[0]["test"]
            anchor=stages[0]["observed"][0]
            known=set()
            for method in plan["pilot_methods"]:
                model=surface(method,points.shape[1],settings)
                rng=np.random.default_rng(seed)
                known.clear()
                for step,item in enumerate(stages,1):
                    elapsed=perf_counter()
                    event=schedule(model,method,step,len(stages))
                    for j in item["observed"]:
                        if j not in known and j!=anchor:
                            axes=np.flatnonzero(points[anchor]!=points[j])
                            model.observe(points[anchor],axes,points[j,axes],float(values[j]-values[anchor]))
                        known.add(j)
                    model.replay(rng,settings["replay"])
                    elapsed=perf_counter()-elapsed
                    assert known.isdisjoint(hold)
                    # Values on the true grid only enter below this point through the reserved targets.
                    axes=np.arange(points.shape[1])
                    predicted=np.array([model.predict_delta(points[anchor],axes,points[j]) for j in hold])
                    actual=values[hold]-values[anchor]
                    scores=error_scores(predicted,actual,plan["epsilon"])
                    distance=np.linalg.norm(points[hold,None]-points[sorted(known)][None,:],axis=2).min(axis=1)
                    median=float(np.median(distance))
                    near=distance<=median
                    errors=np.abs(predicted-actual)
                    results.append({"surface":name,"mask_seed":seed,"stage":step,"method":method,
                                    "nrmse":scores["rmse"]/float(actual.std()) if actual.std() else None,
                                    "near_mae":float(errors[near].mean()),
                                    "far_mae":float(errors[~near].mean()) if (~near).any() else None,
                                    "median_distance":median,
                                    "transition":event,"seconds":elapsed,**scores})
        write_json(out/"summary.json",{"results":results,"elapsed_seconds":perf_counter()-start,"forwards":0})
        meta["status"]="completed"
    except BaseException as exc:
        meta.update(status="failed",error=repr(exc))
        raise
    finally:
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
