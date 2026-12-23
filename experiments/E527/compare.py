"""Decide whether replication improves transfer at the same Forward budget."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]


def compare(paths, plan):
    grouped=defaultdict(dict)
    for root in paths:
        for row in json.loads((root/"summary.json").read_text()):
            if row["forwards"]!=plan["forward_budget"]:
                raise ValueError("Unequal Forward budget")
            points=row["diagnostics"]
            expected=list(range(plan["transfer_diagnostic_forward_interval"],row["forwards"]+1,
                                plan["transfer_diagnostic_forward_interval"]))
            if [x["forward"] for x in points]!=expected:
                raise ValueError("Mismatched diagnostic checkpoints")
            key=row["dataset"],row["method"]
            if row["seed"] in grouped[key]:
                raise ValueError("Duplicate seed")
            grouped[key][row["seed"]]={
                "transfer_rate":mean(x["transfer_improved"] for x in points),
                "transfer_regret":mean(x["transfer_regret"] for x in points),
                "transfer_delta":mean(x["best_selected_delta"] for x in points),
                "validation_nll":row["validation"]["nll"],
                "nll_tokens":row["nll_tokens"],"candidate_queries":row["candidate_queries"]}
    report=[]
    for (task,method), seeds in sorted(grouped.items()):
        base=grouped[task,"C0"]
        if set(seeds)!=set(base) or set(seeds)!=set(plan["seeds"]):
            raise ValueError("Incomplete confirmation seeds")
        if any(x["nll_tokens"]!=base[s]["nll_tokens"] for s,x in seeds.items()):
            raise ValueError("Unequal tokens")
        increases=[seeds[s]["transfer_rate"]-base[s]["transfer_rate"] for s in plan["seeds"]]
        reductions=[base[s]["transfer_regret"]-seeds[s]["transfer_regret"] for s in plan["seeds"]]
        ref=mean(x["transfer_regret"] for x in base.values())
        rel=mean(reductions)/ref if ref>1e-10 else None
        threshold=plan["minimum_agreeing_seeds"]
        count_positive=lambda xs:sum(x>0 for x in xs)>=threshold and median(xs)>0
        report.append({"dataset":task,"method":method,"seeds":seeds,"transfer_gain":mean(increases),
                       "regret_gain":rel,"passes":(count_positive(increases) and mean(increases)>=plan["transfer_gain_pp"]/100)
                          or (rel is not None and count_positive(reductions) and rel>=plan["transfer_regret_relative_gain"])})
    return {"forward_budget":plan["forward_budget"], "runs":[p.name for p in paths], "results":report}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path,nargs="+")
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/experiments/E527.json").read_text())
    print(json.dumps(compare(args.runs,config),indent=2,allow_nan=False))
