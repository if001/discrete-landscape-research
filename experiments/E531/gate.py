"""Freeze the E531 validation decision before accessing the independent test split."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

ROOT=Path(__file__).resolve().parents[2]
PRIOR=("legacy-orthogonal","legacy-additive","legacy-joint","phase8","matched-uniform","matched-field")
INTEGRATED=("direction-2","direction-4","direction-field","direction-constraint","direction-combined")


def distance(row):
    return row["context"]["distance_ge_4"]["accuracy"]


def decide(paths,plan):
    budget=plan["confirm_forwards"]
    stored=defaultdict(dict)
    short={}
    for path in paths:
        run=json.loads((path/"summary.json").read_text())
        if run["test_evaluated"]:
            raise ValueError("Expected a validation-only training run")
        for row in run["results"]:
            task,method,seed=row["dataset"],row["method"],row["seed"]
            if method not in (*PRIOR,*INTEGRATED):
                continue
            key=task,method
            if seed in stored[key]:
                raise ValueError(f"Duplicate seed: {key} {seed}")
            point,=[v for v in row["validation"] if v["forwards"]==budget]
            stored[key][seed]=point
            if task in ("D3","D4"):
                location=path/task/f"seed-{seed}"/method/"short-validation.json"
                score=max(distance({"context":r}) for r in json.loads(location.read_text()).values())
                if task in short and short[task]!=score:
                    raise ValueError("Short-context baseline differs within task")
                short[task]=score
    decisions={}
    for task in plan["datasets"]:
        prior={method:stored[task,method] for method in PRIOR}
        conditions={method:points for (d,method),points in stored.items() if d==task and method in INTEGRATED}
        if not conditions or any(set(rows)!=set(plan["seeds"]) for rows in (*prior.values(),*conditions.values())):
            raise ValueError(f"Incomplete confirmation for {task}")
        seeds=plan["seeds"]
        strongest=min(PRIOR,key=lambda m:mean(p["nll"] for p in prior[m].values()))
        context=(max(PRIOR,key=lambda m:mean(distance(p) for p in prior[m].values()))
                 if task in ("D3","D4") else None)
        comparator=[prior[strongest][seed]["nll"] for seed in seeds]
        members={}
        def passes(scores, threshold):
            return mean(scores)>=threshold and median(scores)>0 and sum(x>0 for x in scores)>=plan["min_agreeing_seeds"]
        for name, method in conditions.items():
            nll=[method[seed]["nll"] for seed in seeds]
            gains=[base-val for base,val in zip(comparator,nll,strict=True)]
            relative=1-mean(nll)/mean(comparator)
            qualified=relative>=plan["min_relative_validation_nll_gain"] and passes(gains,0.)
            row={"nll":nll,"relative_gain":relative,"paired_gain":gains}
            if context is not None:
                accuracy=[distance(method[seed]) for seed in seeds]
                ref_accuracy=[distance(prior[context][seed]) for seed in seeds]
                delta=[a-b for a,b in zip(accuracy,ref_accuracy,strict=True)]
                delta_short=[a-short[task] for a in accuracy]
                quality=plan["min_distance_accuracy_gain"]
                qualified=qualified and passes(delta,quality) and passes(delta_short,quality)
                row|={"distance_accuracy":accuracy,"distance_baseline":ref_accuracy,"short_accuracy":short[task]}
            members[name]=row|{"eligible":qualified}
        eligible=[m for m,row in members.items() if row["eligible"]]
        winner=max(eligible,key=lambda m: members[m]["relative_gain"]) if eligible else None
        decisions[task]={"nll_reference":strongest,"reference_nll":comparator,"distance_reference":context,
                         "methods":members,"extend":winner}
    return {"budget":budget,"run_ids":[path.name for path in paths],"results":decisions}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path,nargs="+")
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/experiments/E531.json").read_text())
    print(json.dumps(decide(args.runs,config),indent=2,allow_nan=False))
