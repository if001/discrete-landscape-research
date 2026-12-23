"""Persist the deterministic artificial observations used by the E522 confirmation."""

import argparse
import itertools
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))
from experiments.E514.run import synthetic_panel,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/experiments/E522.json").read_text())
    start=datetime.now(timezone.utc)
    out=args.output_root/"E522"/f"{start:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",config)
    count=0
    for seed,dim,regime in itertools.product(config["seeds"],config["synthetic_dimensions"],("additive","weak","strong")):
        data=synthetic_panel(dim,np.random.default_rng([seed,dim]),32,32 if dim<=4 else config["observations"],regime)
        base,seen,observations,held,truth,quartets,values,latent=data
        parts=(base[None,:],seen,held,quartets.reshape(-1,dim))
        groups=[{row.tobytes() for row in part} for part in parts]
        if len(set.union(*groups))!=sum(len(part) for part in parts):
            raise ValueError("Artificial training and diagnostic states must be disjoint")
        np.savez_compressed(out/f"s{seed}-{dim}d-{regime}.npz",base=base,seen=seen,observations=observations,
                            held=held,truth=truth,quartets=quartets,quartet_loss=values,oracle_directions=latent)
        count+=1
    write_json(out/"metadata.json",{"status":"completed","panels":count,"numpy":np.__version__,
                                   "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                                   "started_at":start.isoformat(),"source_commit":"ba7776e"})
    print(out.resolve())


if __name__=="__main__":
    main()
