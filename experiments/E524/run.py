"""Time exact suffix replay on matched integer-code candidates."""

import argparse
import json
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from experiments.E514.run import write_json
from landscape.context_data import generate
from landscape.learning import datasets_for
from landscape.partial_forward import DecoderPrefixCache, FinalProjectionCache


def candidate_bank(model, scales, bounds, groups, count, axes, rng):
    arrays = {key: model.get_parameter(key).detach() for key in groups}
    locations = [(key,index) for key,value in arrays.items() for index in range(value.numel())]
    candidates = []
    records = []
    for _ in range(count):
        picked = rng.choice(len(locations), min(len(locations),axes), replace=False)
        edits, replacements = {}, {}
        for i in picked:
            name, location = locations[i]
            edits.setdefault(name, []).append(location)
        for name,indices in edits.items():
            value = arrays[name].clone()
            scale = scales[name]
            offset = 1. if name.endswith("weight") and value.ndim==1 else 0.
            prev = ((value.view(-1)[indices]-offset)/scale).round().to(torch.int16)
            offsets = torch.from_numpy(rng.choice([-4,-2,2,4],len(indices)))
            code = (prev+offsets).clamp(*bounds)
            unchanged = code==prev
            code[unchanged] = prev[unchanged] + torch.where(prev[unchanged]<bounds[1],1,-1)
            value.view(-1)[indices] = code.to(value.dtype)*scale+offset
            replacements[name] = value
            edits[name] = {"indices": indices, "old":prev.tolist(), "new":code.tolist()}
        candidates.append(replacements)
        records.append(edits)
    return candidates,records


@torch.no_grad()
def compare(model,batch,candidates,edits,tolerance):
    tokens=batch[:,:-1].contiguous()
    labels=batch[:,1:].reshape(-1)
    def loss(logits):
        return float(F.cross_entropy(logits.flatten(0,1),labels))
    prep=perf_counter()
    cache=DecoderPrefixCache(model,tokens)
    setup=perf_counter()-prep
    normal=[[],[]]
    partial=[[],[]]
    routes=[]
    t=perf_counter()
    anchor=loss(model(tokens))
    for replacement in candidates:
        logits=functional_call(model,replacement,(tokens,))
        normal[0].append(loss(logits)); normal[1].append(logits)
    full_time=perf_counter()-t
    t=perf_counter()
    cached_anchor=loss(cache.baseline)
    for replacement in candidates:
        logits,route=cache.logits(replacement)
        partial[0].append(loss(logits)); partial[1].append(logits)
        routes.append(route)
    partial_time=perf_counter()-t
    full_nll, cached_nll = map(np.array,(normal[0],partial[0]))
    logits_max=float(max(abs(a-b).max() for a,b in zip(normal[1],partial[1],strict=True)))
    loss_max=float(np.max(np.abs(full_nll-cached_nll)))
    differences=full_nll[:,None]-full_nll
    applicable=np.abs(differences)>2*tolerance
    matches=np.array_equal(np.sign(differences[applicable]),
                           np.sign((cached_nll[:,None]-cached_nll)[applicable]))
    certain=np.abs(full_nll-anchor)>2*tolerance
    acceptance=np.array_equal((full_nll<anchor)[certain],(cached_nll<cached_anchor)[certain])
    legacy_head=None
    if all(set(r)=={"output.weight"} for r in candidates):
        size=model.output.weight.shape[1]
        t=perf_counter()
        old=FinalProjectionCache(model,batch,model.output)
        ref=[]
        for replacement,edit in zip(candidates,edits,strict=True):
            idx=torch.tensor(edit["output.weight"]["indices"])
            delta=(replacement["output.weight"]-model.output.weight).flatten()[idx]
            ref.append(old.loss(idx//size,idx%size,delta))
        legacy_head={"seconds":perf_counter()-t,"max_loss_difference":float(np.max(np.abs(full_nll-ref)))}
    return {"candidate_count":len(candidates),"routes":routes,"logits_max_error":logits_max,"loss_max_error":loss_max,
            "anchor_loss":anchor,"cache_anchor_loss":cached_anchor,"rank_agreement":bool(matches),"accept_agreement":bool(acceptance),
            "full_seconds":full_time,"cache_setup_seconds":setup,"cached_eval_seconds":partial_time,
            "total_cached_seconds":setup+partial_time,"cache_bytes":cache.bytes(),"phase7_head":legacy_head,
            "full_nll":full_nll.tolist(),"cached_nll":cached_nll.tolist(),"candidates":edits,
            "within_tolerance":bool(logits_max<=tolerance and loss_max<=tolerance and matches and acceptance)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--output-root",type=Path,default=ROOT/"runs")
    args=p.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E524.json").read_text())
    learning=json.loads((ROOT/"configs/experiments/E501.json").read_text())
    ref=json.loads((ROOT/learning["reference_config"]).read_text())
    seeds=[plan["pilot_seed"]] if args.smoke or args.pilot else plan["seeds"]
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*learning["int4_bounds"]).scales
    out=args.output_root/"E524"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":plan,"reference":ref,"learning":learning,"seeds":seeds,"smoke":args.smoke})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()}
    write_json(out/"metadata.json",meta)
    results=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            initial=legacy.old.Decoder(**ref["model"])
            centers={n:float(n.endswith("weight") and w.ndim==1) for n,w in initial.named_parameters() if n not in scales}
            affine=scales | {n:(1./32 if c else 1./64) for n,c in centers.items()}
            _,integer,_=legacy.build_arm("rbf",initial,affine,centers,learning,ref)
            write_json(out/"lattice.json",{"centers":centers,"scales":affine,"bounds":learning["int4_bounds"]})
            last=ref["model"]["layers"]-1
            scopes={
                "head":("output.weight",),
                "final-ffn":(f"blocks.{last}.linear1.weight",f"blocks.{last}.linear2.bias"),
                "final-block":(f"blocks.{last}.self_attn.in_proj_weight",f"blocks.{last}.linear1.weight"),
                "early-ffn-and-head":("blocks.0.linear2.weight","output.weight"),
                "early-attention-and-final":("blocks.0.self_attn.out_proj.weight",f"blocks.{last}.linear2.weight"),
                "norm-and-head":("norm.weight","output.weight"),
                "embedding-fallback":("embedding.weight",f"blocks.{last}.linear2.weight")}
            for task in (["D1"] if args.smoke else plan["tasks"]):
                split=datasets_for(task,learning,ref) if task in ("D1","D2") else {
                    key:torch.from_numpy(value[0]) for key,value in generate(
                        task,ref["data"],ref["model"]["context"],plan["context_seed"]).items()}
                indices=np.random.default_rng([seed,int(task[-1])]).choice(len(split["train"]),learning["batch_size"],replace=False)
                batch=split["train"][indices]
                for scope,parameters in scopes.items():
                    counts=[4] if args.smoke else plan["candidate_counts"]
                    t=perf_counter()
                    bank,edits=candidate_bank(integer.model,affine,learning["int4_bounds"],parameters,max(counts),
                                               plan["candidate_axes"],np.random.default_rng([seed,int(task[-1]),524]))
                    proposal_time = perf_counter()-t
                    for count in counts:
                        row=compare(integer.model,batch,bank[:count],edits[:count],plan["absolute_tolerance"])
                        results.append(row | {"dataset":task,"seed":seed,"scope":scope,"batch_indices":indices.tolist(),
                                              "candidate_preparation_seconds":proposal_time*count/max(counts)})
                write_json(out/"summary.json",results)
                print(f"Completed {task} {seed}",flush=True)
        meta["status"]="completed"
    except BaseException as err:
        meta.update(status="failed",error=repr(err))
        raise
    finally:
        meta["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
