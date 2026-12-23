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
from experiments.E521.run import counterfactual_pair
from experiments.E525.run import dataset_set
from landscape.field_grouping import groups_for
from landscape.learning import IntegerState
from landscape.panels import sha256


def locked_pairs(task, data, tags):
    held = data["test"].numpy()
    forbidden = {tuple(row) for split in ("train", "validation", "test") for row in data[split].numpy()}
    pairs = []
    for index in range(32):
        before, after, position = counterfactual_pair(task, held, tags["test"],
                                                     np.random.default_rng([52517, index]), forbidden)
        forbidden.add(tuple(after))
        pairs.append((before, after, position))
    return pairs


@torch.no_grad()
def pair_following(model, pairs, target_bounds, batch_size):
    low, high = target_bounds
    tokens = torch.from_numpy(np.stack([row for before, after, _ in pairs for row in (before, after)]))
    scores = torch.cat([model(batch[:, :-1]) for batch in tokens.split(batch_size)])
    cases = []
    for index, (before, after, pos) in enumerate(pairs):
        original, changed = scores[2 * index:2 * index + 2, pos - 1]
        old, new = int(before[pos]), int(after[pos])
        correct_before = int(original[low:high].argmax()) + low == old
        correct_after = int(changed[low:high].argmax()) + low == new
        margin = (changed[new] - changed[old]) - (original[new] - original[old])
        cases.append({"position": pos, "old": old, "new": new, "before": before.tolist(), "after": after.tolist(),
                      "both_correct": correct_before and correct_after, "changed_target_correct": correct_after,
                      "margin_shift": float(margin)})
    return {"cases": cases, "forwards": len(tokens.split(batch_size)),
            "both_correct_rate": sum(row["both_correct"] for row in cases) / len(cases),
            "mean_margin_shift": sum(row["margin_shift"] for row in cases) / len(cases)}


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
    realized=[]
    splits={}
    short={}
    pairs={}
    budgets=set(config["plan"]["forward_budgets"])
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
        matched_codes={}
        if method not in ("qat","fp32"):
            _, integer, _ = legacy.build_arm("rbf",initial,scales,centers,learning,ref)
            names=integer.names
            current=legacy.MutableCodes(integer).current.copy()
            origin=current.copy()
            changed=np.zeros(len(current),dtype=bool)
            groups=groups_for(names,[integer.codes[n].numel() for n in names],"function")
            scale=np.concatenate([np.full(integer.codes[n].numel(),scales[n]) for n in names])
            l0,l2,queries,unchanged,accepted=0,0.,0,0,set()
        with gzip.open(case/"observations.jsonl.gz","rt") as log:
            for i,line in enumerate(log,1):
                step=json.loads(line)
                assert i==step["step"]
                if not config["arguments"]["matrix"]:
                    assert set(step["batch"]).isdisjoint(row["locked_probe_indices"])
                cumulative[i]=tuple(previous+step[key] for previous,key in zip(cumulative[i-1],("forwards","backwards"),strict=True))
                for c in step.get("candidates",[]):
                    observed.update(c["axes"])
                    if method not in ("qat","fp32"):
                        axes=np.asarray(c["axes"],dtype=np.intp)
                        codes=np.asarray(c["codes"],dtype=np.int16)
                        shift=codes-current[axes]
                        if "old_codes" in c:
                            assert np.array_equal(current[axes],c["old_codes"]),(case,i)
                        l0+=int(np.count_nonzero(shift))
                        l2+=float(np.linalg.norm(shift*scale[axes]))
                        unchanged+=int(not shift.any())
                        queries+=1
                if method not in ("qat","fp32") and step["accepted_axes"]:
                    winner=min(step["candidates"],key=lambda candidate: candidate["delta"] if "delta" in candidate else candidate["loss"])
                    assert winner["axes"]==step["accepted_axes"],(case,i)
                    axes=np.asarray(winner["axes"],dtype=np.intp)
                    codes=np.asarray(winner["codes"],dtype=np.int16)
                    changed[axes] |= current[axes]!=codes
                    current[axes]=codes
                    accepted.update(winner["axes"])
                if method not in ("qat","fp32") and cumulative[i][0] in budgets:
                    matched_codes[cumulative[i][0]]=(i,current.copy())
        assert len(cumulative)==row["steps"]+1
        assert cumulative[row["steps"]]==(row["forwards"],row["backwards"])
        assert len(observed)==row["observed_axes"]
        for result in row["validation"]:
            assert cumulative[result["step"]]==(result["forwards"],result["backwards"])
        if method not in ("qat","fp32"):
            end=torch.load(case/"end-state.pt",weights_only=True)
            saved=np.concatenate([end["codes"][name].numpy().reshape(-1) for name in names]).astype(np.int16)-bounds[0]
            assert np.array_equal(saved,current),case
            assert len(accepted)==row["accepted_axes"]
            if method.startswith("compact"):
                assert set(end["field"])=={"axis_group","group_norm","edges","directions","direction_values","active","coefficients","scale_ids","bandwidths"}
                assert sum(v.numel()*v.element_size() for v in end["field"].values())==row["field_bytes"]
            realized.append({"dataset":task,"seed":seed,"method":method,"candidate_count":queries,
                             "mean_l0":l0/max(queries,1),"mean_real_l2":l2/max(queries,1),
                             "unchanged_candidates":unchanged,"end_codes_exact":True,
                             "changed_axis_rate":float(changed.mean()),
                             "end_displacement_axis_rate":float((current!=origin).mean()),
                             "groups":{name:{"axis_count":len(axes),"changed_axis_rate":float(changed[axes].mean()),
                                              "end_displacement_axis_rate":float((current[axes]!=origin[axes]).mean())}
                                       for name,axes in groups.items()}})
        if allow_test:
            test=legacy.assess_codes(method,initial,state,scales,centers,bounds,data["test"],learning["batch_size"])
            result={"dataset":task,"seed":seed,"method":method,"selected_step":row["selected"]["step"],
                    "training_forwards":row["forwards"],"matrix":config["arguments"]["matrix"],"test":test,
                    "checkpoint_sha256":row["checkpoint_sha256"],"matched_budget_test":[]}
            for budget, (step, point) in matched_codes.items():
                codes={name:torch.from_numpy((part+bounds[0]).astype(np.int8)).reshape_as(integer.codes[name])
                       for name,part in zip(names,np.split(point,integer.ends[:-1]),strict=True)}
                val=legacy.assess_codes(method,initial,codes,scales,centers,bounds,data["validation"],learning["batch_size"])
                expected=next(item for item in row["validation"] if item["forwards"]==budget)
                error.append(abs(val["nll"]-expected["nll"]))
                assert error[-1]<1e-6 and val["accuracy"]==expected["accuracy"],(case,budget)
                metrics=legacy.assess_codes(method,initial,codes,scales,centers,bounds,data["test"],learning["batch_size"])
                if tags is not None:
                    replica=IntegerState(initial,codes,scales,bounds,centers).model
                    metrics["context"]=targeted(replica,data["test"],tags["test"],learning["batch_size"])
                    metrics["context_forwards"]=(len(data["test"])+learning["batch_size"]-1)//learning["batch_size"]
                result["matched_budget_test"].append({"training_forwards":budget,"step":step,
                                                      "validation_recheck_forwards":val["forwards"],**metrics})
            if tags is not None:
                if method=="fp32":
                    initial.load_state_dict(state)
                    model=initial
                else:
                    model=IntegerState(initial,state,scales,bounds,centers).model
                result["context"]=targeted(model,data["test"],tags["test"],learning["batch_size"])
                targets=(4,8) if task=="D3" else (0,8)
                result["choices"]=diagnose(model,data["test"],tags["test"],targets,learning["batch_size"])
                if task not in pairs:
                    pairs[task]=locked_pairs(task,data,tags)
                result["counterfactual"]=pair_following(model,pairs[task],targets,learning["batch_size"])
                result["extra_test_forwards"]=(2*((len(data["test"])+learning["batch_size"]-1)//learning["batch_size"])
                                               +result["counterfactual"]["forwards"])
                if task not in short:
                    short[task]={n:ngram(data["train"].numpy(),data["test"].numpy(),tags["test"],n,
                                      ref["model"]["vocab"],tags["train"][:,:,0]>0) for n in (1,2,4)}
            rows.append(result)
    if allow_test:
        dest=directory/"locked-test.json"
        if dest.exists():
            raise FileExistsError(dest)
        write_json(dest,{"results":rows,"short_context":short})
    audit={"run":directory.name,"confirmed":len(stored["results"]),"matched_validation_checks":len(error)-len(stored["results"]),
           "max_validation_nll_difference":max(error,default=0.),
           "evaluated_test":allow_test,"verified_traces":len(realized),"realized":realized}
    write_json(directory/("verified-final.json" if allow_test else "verified-validation.json"),audit)
    return {key:value for key,value in audit.items() if key!="realized"}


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
